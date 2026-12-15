# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Project gathered sequence rows through a tensor-parallel adapter head."""

from collections.abc import Callable

import torch


def project_adapter_rows(
    forward: Callable,
    hidden: torch.Tensor,
    base_head: torch.nn.Module,
    tp_group: torch.distributed.ProcessGroup,
    weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Keep the original base and adapter TP gradient reductions for each
    chunk."""
    hidden = hidden.to(dtype=(base_head.weight if weight is None else weight).dtype)
    rows = hidden.size(0)
    if getattr(base_head, "sequence_parallel", False):
        from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region

        padding = -rows % tp_group.size()
        if padding:
            hidden = torch.cat((hidden, hidden.new_zeros((padding, *hidden.shape[1:]))))
        hidden = scatter_to_sequence_parallel_region(hidden, group=tp_group)
    logits, bias = forward(hidden, weight=weight, runtime_gather_output=runtime_gather_output)
    return logits[:rows], bias
