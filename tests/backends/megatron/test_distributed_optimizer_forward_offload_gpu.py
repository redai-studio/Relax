# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""NCCL regression for forward offload through real DistributedOptimizer.

Run in a dedicated pytest process, optionally under torchrun for multiple
ranks. Checks real DDP buffers, optimizer shards, clipping, parameter gather
and nonfinite rejection with only rank zero injecting bad gradients. Does not
cover QSA, MoE routing or long-sequence kernels. The candidate also exercises
colocate park/wake between updates with real optimizer-owned state.
"""

import os
import traceback
from argparse import Namespace
from collections.abc import Iterator
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as buffer_module
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.tensor_parallel.layers import set_defaults_if_not_set_tensor_model_parallel_attributes
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from transformer_engine.pytorch.optimizers import FusedAdam

from relax.utils.training.nonfinite_grad import configure_nonfinite_guard, install_nonfinite_guard


@pytest.fixture(scope="module")
def nccl_rank(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    pytest.importorskip("megatron.core", exc_type=ImportError)
    # Both parameterizations use the same torchrun rendezvous. Keep the world
    # group alive so the second case cannot read stale NCCL bootstrap keys.
    assert not dist.is_initialized(), "Run this regression in a dedicated pytest process"
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dist.init_process_group(
        "nccl",
        init_method="env://" if world_size > 1 else (tmp_path_factory.mktemp("nccl") / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        yield rank
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DistributedOptimizer and TE Adam require CUDA")
@pytest.mark.parametrize("overlap", [False, True], ids=["synchronous_gather", "overlapped_gather"])
def test_distributed_optimizer_forward_offload_matches_resident_master(
    monkeypatch: pytest.MonkeyPatch, nccl_rank: int, record_property, overlap: bool
) -> None:
    # Keep lazy: importing relax.backends.megatron runs package initialization
    # side effects; model also imports checkpoint, which patches torch
    # ShardedTensor/EnumerableShardingSpec at import time.
    from relax.backends.megatron import model as module
    from relax.backends.megatron.weight_update.train_offload import _SelectiveOffloadStrategy

    try:
        parallel_state.initialize_model_parallel(create_gloo_process_groups=False)
        config = TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=4, bf16=True, params_dtype=torch.bfloat16
        )

        class TinyMLP(MegatronModule):
            def __init__(self):
                super().__init__(config)
                self.up = torch.nn.Linear(32, 64)
                self.down = torch.nn.Linear(64, 32)

            def forward(self, inputs):
                return self.down(torch.nn.functional.gelu(self.up(inputs)))

        torch.manual_seed(137)
        source = TinyMLP().to(device="cuda", dtype=torch.bfloat16)
        model_bytes = sum(parameter.numel() * parameter.element_size() for parameter in source.parameters())
        assert model_bytes < 1024**2
        models, optimizers = [], []
        for offloaded in (False, True):
            model = TinyMLP().to(device="cuda", dtype=torch.bfloat16)
            model.load_state_dict(source.state_dict())
            for parameter in model.parameters():
                set_defaults_if_not_set_tensor_model_parallel_attributes(parameter)
            # Real dense/expert optimizer children: rejecting the second child
            # must not let the first update ahead of the shared norm guard.
            model.up.weight.allreduce = False
            ddp = DistributedDataParallel(
                config,
                DistributedDataParallelConfig(
                    use_distributed_optimizer=True,
                    grad_reduce_in_fp32=True,
                    overlap_grad_reduce=overlap,
                    overlap_param_gather=overlap,
                    bucket_size=1024,
                    check_for_nan_in_grad=False,
                ),
                model,
            )
            optimizer = get_megatron_optimizer(
                OptimizerConfig(
                    optimizer="adam",
                    lr=0.003,
                    min_lr=0.0001,
                    weight_decay=0.1,
                    adam_beta1=0.9,
                    adam_beta2=0.98,
                    adam_eps=1e-8,
                    clip_grad=0.05,
                    bf16=True,
                    params_dtype=torch.bfloat16,
                    use_distributed_optimizer=True,
                    use_precision_aware_optimizer=True,
                    store_param_remainders=False,
                    main_params_dtype=torch.float32,
                    main_grads_dtype=torch.float32,
                    exp_avg_dtype=torch.float32,
                    exp_avg_sq_dtype=torch.float32,
                    chunked_optimizer_state_offload=offloaded,
                    optimizer_state_offload_fraction=1.0 if offloaded else 0.0,
                    optimizer_state_offload_chunk_size_mb=0,
                ),
                [ddp],
                use_gloo_process_groups=False,
            )
            assert len(optimizer.chained_optimizers) == 2
            for child in optimizer.chained_optimizers:
                assert isinstance(child, DistributedOptimizer)
                assert isinstance(child.optimizer, FusedAdam)
                assert child.optimizer.master_weights
                assert (child._optimizer_state_offloader is not None) == offloaded
            # Keep the overlap comparison unguarded for both variants. The
            # guard rejects overlap only when chunked offload is also enabled.
            if overlap and offloaded:
                with pytest.raises(ValueError, match="overlap_param_gather"):
                    install_nonfinite_guard(optimizer, [ddp], process_group=dist.group.WORLD)
            elif not overlap:
                install_nonfinite_guard(optimizer, [ddp], process_group=dist.group.WORLD)
            models.append(ddp)
            optimizers.append(optimizer)

        offloader = _SelectiveOffloadStrategy([models[1]], optimizers[1], SimpleNamespace(optimizer_cpu_offload=False))
        assert all(not child.optimizer.state for child in optimizers[1].chained_optimizers)
        offloader.offload()
        offloader.reload()
        assert all(not child.optimizer.state for child in optimizers[1].chained_optimizers)
        for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

        args = Namespace(
            empty_unused_memory_level=0,
            megatron_to_hf_mode="raw",
            custom_megatron_before_train_step_hook_path=None,
            ci_test=False,
            seq_length=8,
            micro_batch_size=1,
            decoder_seq_length=None,
            reuse_grad_buf_for_mxfp8_param_ag=False,
            overlap_param_gather=overlap,
            enable_mtp_training=False,
            recompute_loss_function=False,
            use_dynamic_batch_size=False,
            use_rollout_indexer_replay=False,
            mtp_only_training=False,
            bf16=True,
            only_load_weight=False,
            use_precision_aware_optimizer=True,
            store_param_remainders=False,
            chunked_optimizer_state_offload=True,
        )
        monkeypatch.setenv("RELAX_SKIP_NONFINITE_GRAD", "1")
        if overlap:
            with pytest.raises(ValueError, match="overlap_param_gather"):
                configure_nonfinite_guard(args)
        else:
            assert configure_nonfinite_guard(args)
        monkeypatch.setattr(module, "get_args", lambda: args)
        monkeypatch.setattr(module.capture_hooks, "begin_step_for", Mock())
        monkeypatch.setattr(module.capture_hooks, "end_step_for", Mock())
        monkeypatch.setattr(module, "maybe_verify_critic_value_head_movement", Mock())
        monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **_: False)
        monkeypatch.setattr(module, "_is_global_zero_token_step", lambda _: False)
        gather = Mock(wraps=buffer_module.dist_all_gather_func)
        monkeypatch.setattr(buffer_module, "dist_all_gather_func", gather)
        context = {}
        losses = [[], []]

        def assert_residency(variant: int) -> None:
            for optimizer in optimizers[variant].chained_optimizers:
                states = optimizer.optimizer.state.values()
                assert states
                for state in states:
                    for key in ("master_param", "exp_avg", "exp_avg_sq"):
                        assert state[key].device.type == ("cuda" if variant == 0 else "cpu")

        def forward_backward(**_):
            variant, step = context["variant"], context["step"]
            if step:
                assert_residency(variant)
            prediction = models[variant](context["inputs"])
            loss = (prediction.float() - context["targets"]).square().mean()
            losses[variant].append(loss.detach())
            loss.backward()
            models[variant].finish_grad_sync()
            if context.get("bad") is not None and nccl_rank == 0:
                models[variant].module.up.weight.main_grad.view(-1)[0] = context["bad"]
            return []

        monkeypatch.setattr(module, "get_forward_backward_func", lambda: forward_backward)
        schedulers = []
        for optimizer in optimizers:

            def advance_lr(optimizer=optimizer, **_):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.9

            schedulers.append(SimpleNamespace(step=advance_lr))

        gradient_norms = []

        def snapshot():
            torch.cuda.synchronize()
            tensors = [parameter.detach().cpu().clone() for parameter in models[1].parameters()]
            metadata = []
            for child in optimizers[1].chained_optimizers:
                for group in child.optimizer.param_groups:
                    metadata.append((group.get("step"), group["lr"]))
                    for parameter in group["params"]:
                        tensors.extend(
                            value.detach().cpu().clone()
                            for value in child.optimizer.state.get(parameter, {}).values()
                            if isinstance(value, torch.Tensor)
                        )
            return tensors, metadata

        for step in range(4):
            context.update(
                step=step,
                inputs=torch.randn(8, 32, device="cuda", dtype=torch.bfloat16),
                targets=torch.randn(8, 32, device="cuda", dtype=torch.float32),
            )
            if not overlap and step in (0, 2):
                before, metadata = snapshot()
                context.update(variant=1, bad=float("nan") if step == 0 else float("inf"))
                _, norm = module.train_one_step(args, 0, step, [], [models[1]], optimizers[1], schedulers[1], 1, 8)
                assert torch.isnan(torch.tensor(norm))
                assert optimizers[1]._relax_nonfinite_skip_count == (1 if step == 0 else 2)
                after, after_metadata = snapshot()
                assert metadata == after_metadata
                assert len(before) == len(after)
                for left, right in zip(before, after, strict=True):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                assert all(parameter.main_grad.count_nonzero() == 0 for parameter in models[1].parameters())
                context["bad"] = None
            norms = []
            for variant in range(2):
                context["variant"] = variant
                _, norm = module.train_one_step(
                    args, 0, step, [], [models[variant]], optimizers[variant], schedulers[variant], 1, 8
                )
                norms.append(norm)
                assert_residency(variant)
                # Complete the actual DistOpt gather before comparing published
                # weights; next forward still exercises DDP's normal pre-hooks.
                models[variant].start_param_sync(force_sync=True)
            torch.cuda.synchronize()
            assert norms[0] == norms[1]
            gradient_norms.append(norms[0])
            torch.testing.assert_close(losses[0][-1], losses[1][-1], rtol=0, atol=0)
            for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            for left_child, right_child in zip(
                optimizers[0].chained_optimizers, optimizers[1].chained_optimizers, strict=True
            ):
                left_opt, right_opt = left_child.optimizer, right_child.optimizer
                for left_group, right_group in zip(left_opt.param_groups, right_opt.param_groups, strict=True):
                    # FusedAdam skips empty local shards before creating the step counter.
                    assert len(left_group["params"]) == len(right_group["params"])
                    if left_group["params"]:
                        assert left_group["step"] == right_group["step"] == step + 1
                    else:
                        assert "step" not in left_group and "step" not in right_group
                    assert left_group["lr"] == right_group["lr"] > 0
                    for left, right in zip(left_group["params"], right_group["params"], strict=True):
                        for key in ("master_param", "exp_avg", "exp_avg_sq"):
                            torch.testing.assert_close(
                                left_opt.state[left][key].detach().cpu(),
                                right_opt.state[right][key].detach().cpu(),
                                rtol=0,
                                atol=0,
                            )
            offloader.offload()
            parked_state = [
                (state, key, state[key])
                for child in optimizers[1].chained_optimizers
                for state in child.optimizer.state.values()
                for key in ("master_param", "exp_avg", "exp_avg_sq")
            ]
            assert parked_state
            assert all(value.device.type == "cpu" and value.is_pinned() for _, _, value in parked_state)
            assert all(buffer.param_data.untyped_storage().nbytes() == 0 for buffer in models[1].buffers)
            offloader.reload()
            assert all(state[key] is value for state, key, value in parked_state)
            for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        assert gather.call_count >= 8
        assert any(
            not torch.equal(parameter, initial)
            for parameter, initial in zip(models[0].module.parameters(), source.parameters(), strict=True)
        )
        record_property("model_parameter_bytes", model_bytes)
        record_property("gradient_norms", [float(norm) for norm in gradient_norms])
        record_property("param_gather_calls", gather.call_count)
    except BaseException:
        # A peer may still be in NCCL; expose the first failure before collective teardown can wait on it.
        traceback.print_exc()
        raise
    finally:
        torch.cuda.synchronize()
        parallel_state.destroy_model_parallel()
