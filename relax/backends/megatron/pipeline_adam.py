# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Sequence

import torch
from megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload import ChunkedOptimizerStateOffloader


class PipelineAdamState:
    """Move TE Adam state out during forward and back during cooldown or
    gradient finalization."""

    def __init__(self, managers: Sequence[ChunkedOptimizerStateOffloader], microbatches: int) -> None:
        self.managers = [manager for manager in managers if manager._resident_params]
        if microbatches < 2 or not self.managers or not all(m._master_in_optimizer_state for m in self.managers):
            raise ValueError("Pipeline Adam requires multiple microbatches and resident TE Adam state")
        self.remaining = microbatches - 1
        self.prefetched = False
        self.parts = min(6, self.remaining)
        self.part = 0

    def offload(self, _module: torch.nn.Module, _inputs: tuple) -> None:
        # Reentrant checkpoint replay also visits this layer.
        if not torch.is_grad_enabled() and self.part < self.parts:
            self.offload_part()

    def offload_part(self) -> None:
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
