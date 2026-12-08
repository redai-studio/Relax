# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Eligibility for the frozen CPU PLE tables shared by Qwen3.8 and Qwen4."""

import os
import re
from collections.abc import Sequence

import torch
import torch.distributed as dist


QWEN_PLE_TABLE_PATTERN = r"(?:^|\.)(?:per_layer_embedding|ple)\.ple_embedding\.ngram_embedding\.weight$"


def is_frozen_host_qwen_ple(name: str, tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type == "cpu"
        and not tensor.requires_grad
        and name.endswith(".per_layer_embedding.ple_embedding.ngram_embedding.weight")
    )


def frozen_qwen_ple_skip_pattern(
    model: Sequence[torch.nn.Module], process_group: dist.ProcessGroup, *, fsdp_turbo: bool = False
) -> str | None:
    found = trainable = False
    if fsdp_turbo or os.environ.get("QWEN38_PLE_CPU_OFFLOAD", "0") == "1":
        for chunk in model:
            # Host PLE tables are persistent buffers rather than Parameters.
            for name, tensor in (*chunk.named_parameters(), *chunk.named_buffers()):
                if re.search(QWEN_PLE_TABLE_PATTERN, name):
                    found = True
                    trainable |= tensor.requires_grad or tensor.device.type != "cpu"
    status = torch.tensor([found, trainable], dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=process_group)
    return QWEN_PLE_TABLE_PATTERN if status[0].item() and not status[1].item() else None
