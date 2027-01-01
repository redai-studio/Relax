# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise MoK parameter rebinding and gradient accumulation through real
FSDP."""

import traceback
from datetime import timedelta
from pathlib import Path
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.tensor import Replicate, Shard


def _check_close(actual, expected, label):
    actual, expected = actual.float(), expected.float()
    relative_l2 = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
    assert relative_l2 < 0.02, f"{label}: relative L2={relative_l2.item()}"
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.002, msg=lambda message: f"{label}: {message}")


def _worker(rank, rendezvous, replicas):
    from megatron.core import parallel_state as ps
    from megatron.core import tensor_parallel
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear, TERowParallelGroupedLinear
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from megatron.core.transformer.transformer_config import TransformerConfig

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=3))
    ps.initialize_model_parallel(
        expert_model_parallel_size=1, expert_tensor_parallel_size=1, num_distributed_optimizer_instances=replicas
    )
    try:
        tensor_parallel.model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_ffn_hidden_size=256,
            moe_router_topk=2,
            gated_linear_unit=True,
            add_bias_linear=False,
            activation_func=F.silu,
            params_dtype=torch.bfloat16,
            bf16=True,
            gradient_accumulation_fusion=False,
            perform_initialization=False,
            calculate_per_token_loss=True,
            moe_grouped_gemm=True,
            moe_megakernel_backend="mok",
            moe_megakernel_backend_config={
                "fsdp_bf16": True,
                "shared_expert_mode": "native",
                "schedule_capacity_multiplier": 2.0,
            },
        )

        class Unit(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = torch.nn.Module()
                kwargs = dict(
                    config=config,
                    init_method=lambda weight: weight,
                    bias=False,
                    skip_bias_add=True,
                    is_expert=True,
                    num_gemms=2,
                )
                self.experts.linear_fc1 = TEColumnParallelGroupedLinear(input_size=256, output_size=512, **kwargs)
                self.experts.linear_fc2 = TERowParallelGroupedLinear(input_size=256, output_size=256, **kwargs)
                self.mok = MoKMegakernel(config, ps.get_expert_model_parallel_group(), self.experts, None, 2)

            def forward(self, hidden, probabilities, routes):
                return self.mok(hidden, probabilities, routes)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.unit = Unit()

            def forward(self, *args):
                return self.unit(*args)

        model = Model().cuda()
        master = {}
        with torch.no_grad():
            for expert in range(2):
                for layer, shape in ((1, (512, 256)), (2, (256, 256))):
                    generator = torch.Generator(device="cuda").manual_seed(470 + expert * 7 + layer)
                    master[expert, layer] = (
                        (torch.randn(shape, device="cuda", generator=generator) * 0.025).bfloat16().float()
                    )
                    getattr(getattr(model.unit.experts, f"linear_fc{layer}"), f"weight{expert}").copy_(
                        master[expert, layer]
                    )
        ddp = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            num_distributed_optimizer_instances=replicas,
            outer_dp_sharding_strategy="no_shard",
            data_parallel_sharding_strategy="optim_grads_params",
            overlap_param_gather=False,
            overlap_grad_reduce=True,
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.float32,
            megatron_fsdp_grad_comm_dtype=torch.float32,
            bucket_size=1,
            suggested_communication_unit_size=1,
            fsdp_all_gather_in_start_param_sync=False,
        )
        wrapped = FullyShardedDataParallel(config, ddp, model, fsdp_unit_modules=[Unit])
        owner = wrapped.module
        inner = ps.get_expert_data_parallel_group(partial_expert_data_parallel=replicas > 1)
        assert inner.size() == 4 // replicas
        outer = ps.get_inter_distributed_optimizer_instance_group() if replicas > 1 else None
        placements = (Replicate(), Shard(0)) if replicas > 1 else (Shard(0),)
        for step in range(2):
            owner.zero_grad_buffer()
            owner.start_param_sync()
            grads = {key: torch.zeros_like(weight) for key, weight in master.items()}
            for microbatch in range(3):
                generator = torch.Generator(device="cuda").manual_seed(900 + step * 100 + rank * 3 + microbatch)
                hidden = (torch.randn(512, 256, device="cuda", generator=generator) * 0.2).bfloat16().requires_grad_()
                probabilities = (torch.rand(512, 2, device="cuda", generator=generator) * 0.4 + 0.1).requires_grad_()
                routes = torch.ones(512, 2, device="cuda", dtype=torch.bool)
                if microbatch == 1:
                    routes[:, 1] = False  # The second expert receives no tokens in this microbatch.
                derivative = (torch.randn(512, 256, device="cuda", generator=generator) * 0.02).bfloat16()
                reference_hidden = hidden.detach().float().requires_grad_()
                reference_probabilities = probabilities.detach().clone().requires_grad_()
                weights = {key: weight.bfloat16().float().requires_grad_() for key, weight in master.items()}
                expected = torch.zeros_like(reference_hidden)
                for expert in range(2):
                    if microbatch == 1 and expert == 1:
                        continue
                    gate, up = F.linear(reference_hidden, weights[expert, 1]).chunk(2, dim=-1)
                    projected = F.linear(F.silu(gate) * up, weights[expert, 2])
                    expected = expected + projected * reference_probabilities[:, expert, None]
                (expected * derivative.float()).sum().backward()
                owner.is_last_microbatch = microbatch == 2
                actual = wrapped(hidden, probabilities, routes)
                _check_close(actual, expected, "output")
                actual.backward(derivative)
                _check_close(hidden.grad, reference_hidden.grad, "input gradient")
                _check_close(probabilities.grad, reference_probabilities.grad, "router gradient")
                for key, weight in weights.items():
                    if weight.grad is not None:
                        grads[key].add_(weight.grad)
            owner.finish_grad_sync()
            # The reference reduces over all inputs, including the other replica.
            for grad in grads.values():
                dist.all_reduce(grad, group=ps.get_expert_data_parallel_group())
            parameters = owner.param_and_grad_buffer.optimizer_named_parameters
            # Gather every shard shape before local assertions, including empty shards.
            local_rows = torch.tensor([param.to_local().shape[0] for _, param in parameters], device="cuda")
            gathered = [torch.empty_like(local_rows) for _ in range(inner.size())]
            dist.all_gather(gathered, local_rows, group=inner)
            rows_by_rank = torch.stack(gathered).cpu().tolist()
            for index, (name, param) in enumerate(parameters):
                layer = 1 if "linear_fc1" in name else 2
                expert = int(name.rsplit("weight", 1)[1])
                assert param.device_mesh.size() == 4
                assert param.placements == placements
                # A bucket can split individual parameters unevenly, including empty shards.
                local = param.to_local()
                rows = [counts[index] for counts in rows_by_rank]
                assert sum(rows) == param.shape[0]
                start = sum(rows[: dist.get_rank(inner)])
                expected_grad = grads[expert, layer].narrow(0, start, local.shape[0])
                if local.numel() == 0:
                    assert param.grad is None
                    continue
                assert param.grad.device_mesh == param.device_mesh
                _check_close(param.grad.to_local(), expected_grad, name)
                with torch.no_grad():
                    local.add_(param.grad.to_local(), alpha=-0.01)
                    if outer is not None:
                        copies = [torch.empty_like(local) for _ in range(replicas)]
                        dist.all_gather(copies, local.contiguous(), group=outer)
                        torch.testing.assert_close(copies[0], copies[1], rtol=0, atol=0)
            owner.install_optimized_model_weights()
            for key, weight in master.items():
                weight.add_(grads[key], alpha=-0.01)
        owner.synchronize_param_gather()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four GPUs for real expert parameter sharding")
@pytest.mark.parametrize("replicas", [1, 2], ids=["fsdp", "hsdp"])
def test_mok_fsdp_rebinds_weights_and_accumulates_microbatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replicas: int
):
    if torch.cuda.get_device_capability(0)[0] != 10:
        pytest.skip("The pinned MoK extension requires Blackwell")
    pytest.importorskip("mok")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    monkeypatch.setenv("NVSHMEM_DISABLE_NCCL", "1")
    context = mp.spawn(_worker, args=((tmp_path / "mok-fsdp").as_uri(), replicas), nprocs=4, join=False)
    try:
        deadline = monotonic() + 240
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail("MoK FSDP workers exceeded 240 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
