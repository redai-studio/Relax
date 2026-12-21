# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Static DeepEP expert placement for GLM Flash SFT."""

import json
from argparse import Namespace
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import chain
from pathlib import Path

import torch
import torch.distributed as dist

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _inverse(order: list[int]) -> list[int]:
    inverse = [0] * len(order)
    for dst, src in enumerate(order):
        inverse[src] = dst
    return inverse


@torch.no_grad()
def _exchange(moe: torch.nn.Module, order: list[int]) -> None:
    """Move each expert to its destination in the EP group."""
    group = moe.ep_group
    rank = dist.get_rank(group)
    size = dist.get_world_size(group)
    count = moe.num_local_experts
    sends = [[] for _ in range(size)]
    receives = [[] for _ in range(size)]
    for slot, expert in enumerate(order):
        src, i = divmod(expert, count)
        dst, j = divmod(slot, count)
        if src == rank:
            sends[dst].append(i)
        if dst == rank:
            receives[src].append(j)

    for fc in (moe.experts.linear_fc1, moe.experts.linear_fc2):
        weights = [getattr(fc, f"weight{i}") for i in range(count)]
        source = torch.stack([weights[i] for i in chain.from_iterable(sends)])
        target = torch.empty_like(source)
        dist.all_to_all_single(target, source, list(map(len, receives)), list(map(len, sends)), group=group)
        for row, i in enumerate(chain.from_iterable(receives)):
            weights[i].copy_(target[row])
        del source, target


def install(model: Sequence[torch.nn.Module], args: Namespace, model_type: str) -> None:
    """Apply the layout between HF import and optimizer reload."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    if (
        model_type != "glm5_next"
        or args.loss_type != "sft"
        or not args.bf16
        or args.fp8
        or args.lora_rank
        or args.add_bias_linear
        or not args.moe_grouped_gemm
        or args.expert_tensor_parallel_size != 1
        or args.moe_token_dispatcher_type != "flex"
        or args.moe_flex_dispatcher_backend != "deepep"
    ):
        raise ValueError("GLM Flash expert placement requires BF16 DeepEP SFT with bias-free grouped experts and ETP1")
    if args.overlap_param_gather or args.async_save or (args.save and not args.no_save_optim):
        raise ValueError("Expert placement requires synchronous weights-only saves and no parameter gather overlap")

    layout = json.loads(Path(Envs.RELAX_GLM53_EXPERT_LAYOUT).read_text())
    for part in model:
        layers = []
        for moe in part.modules():
            if not isinstance(moe, MoELayer):
                continue
            # The FFN is the second hybrid module in each physical layer.
            layer = moe.layer_number // 2 - 1
            order = layout[str(layer)]
            count = dist.get_world_size(moe.ep_group) * moe.num_local_experts
            if sorted(order) != list(range(count)):
                raise ValueError(f"Expected a permutation of {count} expert IDs for GLM layer {layer}")
            manager = moe.token_dispatcher._comm_manager
            if not hasattr(manager, "_relax_expert_slots"):
                raise RuntimeError("Expert placement requires the Relax DeepEP dispatcher patch")
            _exchange(moe, order)
            moe._relax_expert_order = order
            # TopK probabilities and router bias use logical IDs. Preserve DeepEP's dropped-token sentinel.
            manager._relax_expert_slots = torch.tensor(
                _inverse(order) + [-1], device=moe.experts.linear_fc1.weight0.device
            )
            layers.append(layer)
        logger.info("GLM expert layout installed for layers %s", layers)


@contextmanager
def logical_expert_order(model: Sequence[torch.nn.Module]) -> Iterator[None]:
    """Expose logical expert IDs during a synchronous save."""
    if not Envs.RELAX_GLM53_EXPERT_LAYOUT:
        yield
        return

    layers = [moe for part in model for moe in part.modules() if hasattr(moe, "_relax_expert_order")]
    for moe in layers:
        _exchange(moe, _inverse(moe._relax_expert_order))
    try:
        yield
    finally:
        for moe in layers:
            _exchange(moe, moe._relax_expert_order)
