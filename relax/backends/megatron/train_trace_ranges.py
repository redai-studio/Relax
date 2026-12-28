# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Training annotations for a selected rank's active PyTorch trace."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from typing import Any

import torch


def _active(args: Any) -> bool:
    if not getattr(args, "use_pytorch_profiler", False) or not torch.autograd._profiler_enabled():
        return False
    from relax.utils.profile_utils import _should_profile_train_rank

    return _should_profile_train_rank(args)


def train_range(args: Any, name: str, *ids: int) -> AbstractContextManager:
    return torch.profiler.record_function(name.format(*ids)) if _active(args) else nullcontext()


class _ComputeRange:
    """Attach host annotations to the existing Megatron timer protocol without
    synchronizing."""

    def __init__(self, phase: str):
        self.phase = phase
        self.next_id = 0
        self.scope = ExitStack()
        self.timer: Any = None

    def start(self, *args: Any, **kwargs: Any) -> None:
        self.timer.start(*args, **kwargs)
        self.scope.enter_context(torch.profiler.record_function(f"relax/microbatch/{self.phase}/id={self.next_id}"))
        self.next_id += 1

    def stop(self, *args: Any, **kwargs: Any) -> None:
        self.scope.close()
        self.timer.stop(*args, **kwargs)


@contextmanager
def _annotate_compute_timers(config: Any, ranges: dict[str, _ComputeRange]) -> Iterator[None]:
    from megatron.core.timers import DummyTimer

    original = config.timers
    dummy = DummyTimer()

    def lookup(name: str, *args: Any, **kwargs: Any) -> Any:
        timer = original(name, *args, **kwargs) if original is not None else dummy
        annotation = ranges.get(name)
        if annotation is None:
            return timer
        annotation.timer = timer
        return annotation

    config.timers = lookup
    try:
        yield
    finally:
        config.timers = original
        for annotation in ranges.values():
            annotation.scope.close()


def microbatch_trace_ranges(args: Any, chunks: Sequence[Any], schedule: Callable) -> AbstractContextManager:
    if not _active(args) or len(chunks) != 1:
        return nullcontext()

    from megatron.core import mpu
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.utils import get_model_config

    config = get_model_config(chunks[0])
    # In these schedules forward current_microbatch starts at zero and increases by one.
    # Backward consumes the same graphs in FIFO order, even for a variable-length stream.
    # Each invocation creates fresh counters. Interleaved and combined schedules have
    # different ordering and retain only the enclosing update and optimizer annotations.
    if mpu.get_virtual_pipeline_model_parallel_world_size() is not None:
        return nullcontext()
    if schedule in (
        schedules.forward_backward_no_pipelining,
        schedules.forward_backward_pipelining_without_interleaving,
    ):
        if schedule is schedules.forward_backward_no_pipelining and config.overlap_moe_expert_parallel_comm:
            return nullcontext()
        helpers = schedules
    else:
        from . import streaming_schedules

        if schedule not in (
            streaming_schedules.streaming_forward_backward_no_pipelining,
            streaming_schedules.streaming_forward_backward_pipelining_without_interleaving,
        ):
            return nullcontext()
        helpers = streaming_schedules

    # Streaming imports its helpers by value and may have loaded before the RCD
    # hooks. Inspect the functions this schedule actually calls to avoid gaps
    # and duplicate microbatch ranges in either import order.
    ranges = {}
    if not getattr(helpers.forward_step, "_relax_rcd_microbatch_range", False):
        ranges["forward-compute"] = _ComputeRange("fwd")
    if not getattr(helpers.backward_step, "_relax_rcd_microbatch_range", False):
        ranges["backward-compute"] = _ComputeRange("bwd")
    return _annotate_compute_timers(config, ranges) if ranges else nullcontext()
