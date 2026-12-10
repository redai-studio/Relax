# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise singleton expert buffers through real FSDP backward hooks."""

import traceback
from datetime import timedelta
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, rendezvous):
    from megatron.core import parallel_state as ps
    from megatron.core import tensor_parallel
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
    from megatron.core.transformer.transformer_config import TransformerConfig

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=2))
    ps.initialize_model_parallel(expert_model_parallel_size=4, expert_tensor_parallel_size=1)
    try:
        tensor_parallel.model_parallel_cuda_manual_seed(123)
        for per_token, increments, expected in [(False, [1, 2], 0.75), (True, [1, 1 / 512], 1 + 1 / 512)]:
            config = TransformerConfig(
                num_layers=1,
                hidden_size=128,
                num_attention_heads=4,
                num_moe_experts=4,
                params_dtype=torch.bfloat16,
                bf16=True,
                calculate_per_token_loss=per_token,
                gradient_accumulation_fusion=False,
            )

            class Unit(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.experts = torch.nn.Module()
                    self.experts.weight = torch.nn.Parameter(torch.ones(8, device="cuda", dtype=torch.bfloat16))
                    self.experts.weight.allreduce = False

                def forward(self, value):
                    return self.experts.weight.float().sum() * value

            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.config = config
                    self.unit = Unit()
                    self.root = torch.nn.Module()
                    self.root.experts = torch.nn.Module()
                    self.root.experts.weight = torch.nn.Parameter(torch.ones(8, device="cuda", dtype=torch.bfloat16))
                    self.root.experts.weight.allreduce = False
                    self.root.experts.tied = self.root.experts.weight

                def forward(self, value):
                    shared = (self.root.experts.weight.float() + self.root.experts.tied.float()) * 0.5
                    return self.unit(value) + shared.sum() * value

            model = Model()
            ddp = DistributedDataParallelConfig(
                use_megatron_fsdp=True,
                data_parallel_sharding_strategy="optim_grads_params",
                overlap_param_gather=False,
                overlap_grad_reduce=True,
                megatron_fsdp_main_params_dtype=torch.float32,
                megatron_fsdp_main_grads_dtype=torch.float32,
                megatron_fsdp_grad_comm_dtype=torch.bfloat16,
                gradient_reduce_div_fusion=True,
                bucket_size=1,
                suggested_communication_unit_size=1,
                fsdp_all_gather_in_start_param_sync=False,
            )
            wrapped = FullyShardedDataParallel(config, ddp, model, fsdp_unit_modules=[Unit])
            owner = wrapped.module
            owner.zero_grad_buffer()
            owner.start_param_sync()
            with owner.no_sync():
                wrapped(torch.tensor(increments[0], device="cuda", dtype=torch.float32, requires_grad=True)).backward()
            wrapped(torch.tensor(increments[1], device="cuda", dtype=torch.float32, requires_grad=True)).backward()
            assert owner.raw_param["root.experts.weight"]._is_shared
            for _ in range(2):
                # Waiting/binding an already completed iteration must not scale twice.
                owner.finish_grad_sync()
                values = list(owner.param_and_grad_buffer.optimizer_named_parameters)
                assert len(values) == 2
                for name, param in values:
                    assert param.device_mesh.size() == 1, name
                    actual = param.grad.to_local()
                    torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)
            owner.synchronize_param_gather()
            del wrapped, owner, model
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four GPUs for EP4/EDP1 FSDP hooks")
def test_fsdp_singleton_expert_gradients_obey_microbatch_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    context = mp.spawn(_worker, args=((tmp_path / "singleton-fsdp").as_uri(),), nprocs=4, join=False)
    try:
        deadline = monotonic() + 180
        while not context.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail("FSDP workers exceeded 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
