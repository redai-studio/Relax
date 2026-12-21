# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import time
from argparse import Namespace
from collections.abc import Sequence

import torch
from megatron.core import mpu
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.utils import get_model_config

from relax.engine.sft.runtime import is_sft_mode
from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.utils.data.wholepack_policy import enabled as wholepack_enabled
from relax.utils.training.tensor_backuper import TensorBackuper


def validate_resident_cp(args, config):
    unsupported_router = args.num_experts and (
        config.moe_aux_loss_coeff != 0
        or config.moe_z_loss_coeff
        or config.moe_router_enable_expert_bias
        or config.moe_router_load_balancing_type not in ("none", "aux_loss")
    )
    if (
        not is_sft_mode(args)
        or not getattr(args, "dynamic_context_parallel", False)
        or args.qkv_format != "thd"
        or not args.bf16
        or not args.calculate_per_token_loss
        or not args.use_dynamic_batch_size
        or not args.balance_data
        or getattr(args, "use_dynamic_global_batch_size", False)
        or args.seq_length > args.max_tokens_per_gpu
        or not args.use_distributed_optimizer
        or args.overlap_param_gather
        or unsupported_router
        or args.allgather_cp
        or args.kl_coef
        or args.use_kl_loss
        or args.opd_teacher_load
        or getattr(args, "sft_predict_interval", None) is not None
        or args.save
        or args.lora_rank
        or getattr(args, "fp8", None)
        or getattr(args, "sft_async_prepack", False)
        or getattr(args, "use_routing_replay", False)
        or getattr(args, "enable_mtp_training", False)
        or getattr(args, "cuda_graph_impl", None) not in (None, "none")
        or wholepack_enabled(args)
        or args.global_batch_size % (args.data_parallel_size * args.context_parallel_size)
    ):
        raise ValueError(
            "Resident CP requires BF16 THD SFT with raw balanced batches, "
            "distributed optimizer, and complete batches divisible by logical DP. "
            "MoE routing must leave auxiliary losses and expert bias updates disabled."
        )


def available_cp_sizes(physical: int) -> list[int]:
    """Use only prebuilt groups matching the data iterator's contiguous
    subdivisions."""
    import torch.distributed as dist

    physical_ranks = dist.get_process_group_ranks(mpu.get_context_parallel_group())
    cp_rank = mpu.get_context_parallel_rank()
    available = []
    for width in range(1, physical + 1):
        if physical % width:
            continue
        try:
            group = mpu.get_dynamic_data_context_parallel_groups(group_size=width)
        except (AssertionError, KeyError, ValueError):
            continue
        start = cp_rank // width * width
        if group is not None and dist.get_process_group_ranks(group) == physical_ranks[start : start + width]:
            available.append(width)
    if physical not in available:
        raise ValueError("Dynamic CP groups do not match the training layout")
    return available


class ResidentContextParallel:
    """Switch between prebuilt CP groups while retaining the training
    objects."""

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        optimizer: MegatronOptimizer,
        scheduler: OptimizerParamScheduler,
    ) -> None:
        config = get_model_config(model[0])
        validate_resident_cp(args, config)
        self.args = args
        self._optimizer_children = getattr(optimizer, "chained_optimizers", (optimizer,))
        self.scheduler = scheduler
        self.initial_steps = scheduler.num_steps
        settings = args.sft_updates["resident_context_parallel"]
        if settings is True:
            self.reset_optimizer_history = True
        elif (
            isinstance(settings, dict)
            and settings.keys() <= {"reset_optimizer_history"}
            and type(settings.get("reset_optimizer_history", True)) is bool
        ):
            self.reset_optimizer_history = settings.get("reset_optimizer_history", True)
        else:
            raise ValueError("resident_context_parallel expects true or a reset_optimizer_history boolean setting")

        def parameters():
            for index, chunk in enumerate(model):
                for name, param in chunk.named_parameters():
                    yield f"{index}.{name}", param

        self.weights = TensorBackuper.create(parameters, single_tag=None)
        self.weights.backup("initial")
        self._parameters = parameters
        self._parameter_storage = tuple((name, param.data_ptr()) for name, param in parameters())
        self.options = available_cp_sizes(args.context_parallel_size)
        self.args._sft_resident_cp_size = args.context_parallel_size
        self.args._sft_trial.cp_microbatches = 0

    def plan(self, candidate: object) -> UpdatePlan:
        supported = type(candidate) is int and candidate in self.options
        return UpdatePlan(
            level=1,
            artifacts=(),
            reason="" if supported else f"Choose a prebuilt CP group from {self.options}",
            supported=supported,
        )

    @torch.no_grad()
    def _restore_trial_state(self) -> dict[str, float]:
        started = time.monotonic()
        self.weights.restore("initial")
        weights_restored = time.monotonic()
        for child in self._optimizer_children:
            if child.optimizer is not None:
                child.reload_model_params()
        masters_restored = time.monotonic()
        if self.reset_optimizer_history:
            cleared_tensors = set()
            for child in self._optimizer_children:
                inner = child.optimizer
                if inner is None:
                    continue
                for optimizer in (inner, *getattr(inner, "sub_optimizers", ())):
                    for group in optimizer.param_groups:
                        if "step" in group:
                            group["step"] = 0
                    for state in optimizer.state.values():
                        for key in ("step", "exp_avg", "exp_avg_sq", "momentum_buffer"):
                            value = state.get(key)
                            if isinstance(value, torch.Tensor) and id(value) not in cleared_tensors:
                                value.zero_()
                                cleared_tensors.add(id(value))
                            elif key == "step" and isinstance(value, (int, float)):
                                state[key] = 0
        self.scheduler.num_steps = self.initial_steps
        self.scheduler.step(0)
        torch.cuda.synchronize()
        return {
            "weight_restore_s": weights_restored - started,
            "master_refresh_s": masters_restored - weights_restored,
            "optimizer_reset_s": time.monotonic() - masters_restored,
        }

    def prepare(self, candidate: int) -> PreparedUpdate:
        previous = self.args._sft_resident_cp_size
        timings = {}

        def activate(size: int) -> None:
            started = time.monotonic()
            timings.update(self._restore_trial_state())
            self.args._sft_resident_cp_size = size
            timings["switch_s"] = time.monotonic() - started

        def witness() -> dict:
            microbatches = self.args._sft_trial.cp_microbatches
            requested = self.args._sft_resident_cp_size
            actual = mpu.get_dynamic_data_context_parallel_groups(group_size=requested).size()
            storage_reused = self._parameter_storage == tuple(
                (name, param.data_ptr()) for name, param in self._parameters()
            )
            return {
                "executed": (
                    microbatches > 0 and actual == requested and storage_reused and self.args._sft_trial.optimizer_ok
                ),
                "pid": os.getpid(),
                "parameter_storage_reused": storage_reused,
                "optimizer_history_reset": self.reset_optimizer_history,
                "tp": mpu.get_tensor_model_parallel_world_size(),
                "ep": mpu.get_expert_model_parallel_world_size(),
                "effective_cp": actual,
                "effective_dp": mpu.get_data_parallel_world_size(with_context_parallel=True) // actual,
                "microbatches": microbatches,
                **timings,
            }

        return PreparedUpdate(
            identity=f"cp={candidate}",
            commit=lambda: activate(candidate),
            rollback=lambda: activate(previous),
            witness=witness,
        )
