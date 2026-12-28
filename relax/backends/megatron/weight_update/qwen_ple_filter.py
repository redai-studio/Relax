# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Eligibility for frozen PLE tables shared by Qwen3.8 and Qwen4."""

import os
import re
from collections.abc import Sequence

import torch
import torch.distributed as dist


# FSDP Turbo owns a replicated table. Only the other two layouts have a
# Megatron Bridge mapping that can assemble HF shards from local rows.
_TP_TABLE = r"per_layer_embedding\.ple_embedding\.ngram_embedding"
_EP_TABLE = r"ple\.ple_embedding"
_FSDP_TABLE = r"ple\.ple_embedding\.ngram_embedding"
_BRIDGE_TABLE_PATTERN = rf"(?:^|\.)(?:{_TP_TABLE}|{_EP_TABLE})\.weight$"
QWEN_PLE_TABLE_PATTERN = rf"(?:^|\.)(?:{_TP_TABLE}|{_EP_TABLE}|{_FSDP_TABLE})\.weight$"


def is_mindspeed_ple_table(name: str) -> bool:
    return re.search(rf"(?:^|\.){_EP_TABLE}\.weight$", name) is not None


def is_bridge_ple_table(name: str) -> bool:
    return re.search(_BRIDGE_TABLE_PATTERN, name) is not None


def is_qwen_ple_table(name: str) -> bool:
    return re.search(QWEN_PLE_TABLE_PATTERN, name) is not None


def frozen_hf_ple_skip_pattern(model: Sequence[torch.nn.Module], process_group: dist.ProcessGroup) -> str:
    """Validate all model shards before any rank starts filtering Bridge
    weights."""
    found = trainable = False
    for chunk in model:
        for name, param in chunk.named_parameters():
            if is_bridge_ple_table(name):
                found = True
                trainable |= param.requires_grad

    status = torch.tensor([found, trainable], dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=process_group)
    if not status[0].item() or status[1].item():
        raise ValueError("--rollout-load-frozen-ple-from-hf requires frozen Bridge PLE parameters")
    return _BRIDGE_TABLE_PATTERN


def frozen_qwen_ple_skip_pattern(
    model: Sequence[torch.nn.Module], process_group: dist.ProcessGroup, *, fsdp_turbo: bool = False
) -> str | None:
    found = trainable = False
    if fsdp_turbo or os.environ.get("QWEN38_PLE_CPU_OFFLOAD", "0") == "1":
        for chunk in model:
            # Host PLE tables are persistent buffers rather than Parameters.
            for name, tensor in (*chunk.named_parameters(), *chunk.named_buffers()):
                if is_qwen_ple_table(name):
                    found = True
                    trainable |= tensor.requires_grad or tensor.device.type != "cpu"
    status = torch.tensor([found, trainable], dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=process_group)
    return QWEN_PLE_TABLE_PATTERN if status[0].item() and not status[1].item() else None
