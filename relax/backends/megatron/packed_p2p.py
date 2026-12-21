# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Derive pipeline receive shapes from the GLM Flash THD partition."""

from argparse import Namespace
from typing import Any

import torch
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    _build_default_pg_collection,
    _get_pipeline_hidden_size,
    get_schedule_table,
)

from relax.backends.megatron.data import DataIterator


class _PackedP2P(P2PCommunicator):
    def __init__(self, pp_group: torch.distributed.ProcessGroup, config: Any, sizes: list[int], check: bool) -> None:
        super().__init__(pp_group, config)
        self.check = check
        width = _get_pipeline_hidden_size(config)
        table = get_schedule_table(
            len(sizes), config.virtual_pipeline_model_parallel_size or 1, config.microbatch_group_size_per_vp_stage
        )
        # Backward reverses chunk IDs but keeps the microbatch order. The physical
        # endpoints skip the first scheduled chunk in each group in one direction.
        forward = [[sizes[m], 1, width] for m, c in table if c or not self.is_pp_first_stage]
        backward = [[sizes[m], 1, width] for m, c in table if c or not self.is_pp_last_stage]
        self.forward_shapes = iter(forward)
        self.backward_shapes = iter(backward)

    def _communicate_shapes(
        self,
        tensor_send_next: torch.Tensor | None,
        tensor_send_prev: torch.Tensor | None,
        recv_prev: bool,
        recv_next: bool,
    ) -> tuple[list[int], list[int]]:
        prev = next(self.forward_shapes) if recv_prev else [0, 0, 0]
        following = next(self.backward_shapes) if recv_next else [0, 0, 0]
        if self.check:
            actual = super()._communicate_shapes(tensor_send_next, tensor_send_prev, recv_prev, recv_next)
            if actual != (prev, following):
                raise ValueError(f"THD pipeline shape mismatch {actual} vs {(prev, following)}")
        return prev, following


def packed_pipeline_kwargs(args: Namespace, config: Any, data: DataIterator, count: int, mode: str) -> dict[str, Any]:
    if (
        mode not in ("check", "plan")
        or args.loss_type != "sft"
        or args.qkv_format != "thd"
        or config.context_parallel_size != 1
        or not config.sequence_parallel
        or not config.variable_seq_lengths
        or config.pipeline_p2p_fixed_shape
        or data.micro_batch_indices is None
        or data.dummy_micro_batch_offsets
    ):
        raise ValueError("Expected dynamic THD SFT with CP1, SP, and explicit microbatches")
    tp = config.tensor_model_parallel_size
    multiple = tp * args.data_pad_size_multiplier
    lengths = data.rollout_data["total_lengths"]
    sizes = []
    for mb in range(data.offset, data.offset + count):
        size = sum(lengths[i] for i in data.micro_batch_indices[mb])
        sizes.append((size + (-size) % multiple) // tp)
    groups = _build_default_pg_collection()
    comm = _PackedP2P(groups.pp, config, sizes, mode == "check")
    return {"p2p_communicator": comm, "pg_collection": groups}
