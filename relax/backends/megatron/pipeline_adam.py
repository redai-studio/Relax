# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Sequence

import torch
from megatron.core import mpu
from megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload import ChunkedOptimizerStateOffloader
from megatron.core.optimizer.optimizer import ChainedOptimizer
from megatron.core.pipeline_parallel.schedules import get_pp_rank_microbatches, get_schedule_table
from megatron.core.utils import get_model_config


class PipelineAdamState:
    """Move TE Adam state out during forward and back during cooldown or
    gradient finalization."""

    @classmethod
    def create(
        cls, model: Sequence[torch.nn.Module], optimizer: ChainedOptimizer, microbatches: int
    ) -> "PipelineAdamState | None":
        managers = [m for m in ChainedOptimizer._iter_optimizer_state_offloaders(optimizer) if m._resident_params]
        if not managers or not all(m._master_in_optimizer_state for m in managers):
            return None
        return cls(managers, model, microbatches)

    def __init__(
        self, managers: Sequence[ChunkedOptimizerStateOffloader], model: Sequence[torch.nn.Module], microbatches: int
    ) -> None:
        self.managers = managers
        config = get_model_config(model[0])
        group = config.microbatch_group_size_per_vp_stage
        table = get_schedule_table(microbatches, len(model), group)
        _, _, warmup, _ = get_pp_rank_microbatches(microbatches, len(model), group)
        first = mpu.get_pipeline_model_parallel_rank() == 0

        # Spread D2H over one physical pipeline round trip, finishing before the first backward.
        # 1F1B starts with a forward. Downstream ranks also have the initial receive wait.
        forwards = min(warmup + 1, len(table))
        self.parts = min(2 * (config.pipeline_model_parallel_size - 1), forwards + int(not first))
        self.part = 0

        # Backward reverses chunk IDs but preserves microbatch order. On PP0 overlap H2D with
        # the last two backwards. Downstream ranks have time during gradient finalization.
        batch, chunk = table[-2]
        self.prefetch_chunk = model[len(model) - 1 - chunk] if first else None
        self.remaining = batch + 1
        self.prefetched = False

    def offload_part(self, *_: object) -> None:
        # All slices have been queued by the time checkpoint replay visits this layer.
        if self.part == self.parts:
            return
        for manager in self.managers:
            manager._schedule_state_d2h(manager._resident_params[self.part :: self.parts])
        self.part += 1

    def attach(self, output: torch.Tensor) -> None:
        self.remaining -= 1
        if self.remaining == 0:
            output.register_hook(self.prefetch)

    def prefetch(self, _grad: torch.Tensor | None = None) -> None:
        if self.part != self.parts:
            raise RuntimeError("Pipeline Adam prefetch started before offload completed")
        for manager in self.managers:
            copies = []
            for param in manager._resident_params:
                for key, host in manager._cpu_state.get(param, {}).items():
                    state = manager.optimizer.state[param]
                    assert state[key] is host
                    device = torch.empty_like(host, device=param.device)
                    state[key] = device
                    copies.append((device, host))

            # Allocate on the compute stream, reusing storage released by the preceding backwards.
            manager._order_h2d_after_source_streams()
            with torch.cuda.stream(manager._h2d_stream):
                for device, host in copies:
                    device.copy_(host, non_blocking=True)
                    device.record_stream(manager._h2d_stream)
        self.prefetched = True

    def wait(self) -> None:
        if not self.prefetched:
            raise RuntimeError("Pipeline Adam prefetch did not run")
        for manager in self.managers:
            torch.cuda.current_stream().wait_stream(manager._h2d_stream)
