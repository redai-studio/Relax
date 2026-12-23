# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Packed sequence dimensions and microbatch layout binding for V4.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from ..runtime import v41_pack_pre, v41_unpack_pre
from .layout import ThdLayout


if TYPE_CHECKING:
    from ..runtime import V41CarryPlan, V41Runtime


def bind_layout(packed_seq_params: Any, cp_group: Any, local_length: int | None = None) -> ThdLayout:
    """Read the layout retained by this forward's checkpoint closure.

    Model.forward attaches it to a shallow copy of PackedSeqParams, so cached
    device metadata cannot remain attached to the caller's reusable batch.
    Direct layer calls can construct the same layout from its CPU boundaries.
    """
    cp_rank = cp_group.rank() if cp_group is not None else 0
    cp_size = cp_group.size() if cp_group is not None else 1
    layout = getattr(packed_seq_params, "v41_thd_layout", None)
    if layout is None:
        layout = ThdLayout.from_packed_seq_params(
            packed_seq_params, cp_rank=cp_rank, cp_size=cp_size, seqlen_local=local_length
        )
    if layout.cp_size != cp_size or layout.global_start != cp_rank * layout.local_length:
        raise ValueError("DeepSeek V4.1 packed layout does not match the model's context-parallel group.")
    if local_length is not None and layout.local_length != local_length:
        raise ValueError("DeepSeek V4.1 packed layout does not match the layer's local sequence length.")
    return layout


def carry_dimensions(plan: V41CarryPlan, s: int, b: int, layout: ThdLayout) -> tuple[int, dict[int, int], int]:
    local_length = s * plan.tp_size if plan.sequence_parallel else s
    if b != 1:
        raise ValueError("DeepSeek V4.1 THD carry requires a singleton batch dimension.")
    if layout.local_length != local_length or layout.cp_size != plan.cp_size:
        raise ValueError("DeepSeek V4.1 THD carry does not match the packed sequence/CP layout.")
    # Index keys and their latents share the same visible interval.
    compressed_lengths = {}
    for key in plan.latent_keys:
        first, stop = layout.latent_range(plan.compress_ratios[key])
        compressed_lengths[key] = stop - first
    candidate_width = (
        layout.candidate_width(plan.candidate_ratio) if plan.candidates and plan.candidate_ratio > 0 else 0
    )
    return local_length, compressed_lengths, candidate_width


class _FrozenState(NamedTuple):
    ids: torch.Tensor | None
    topk: torch.Tensor | None
    candidates: torch.Tensor | None
    index_k: dict[int, torch.Tensor]
    latent_key: int | None


class StageCarry:
    """One THD forward's local checkpoint boundaries.

    PP still uses the wire format.
    """

    def __init__(self, streams: int) -> None:
        self.streams = streams
        self.frozen: dict[int, _FrozenState] = {}
        self.mhc_projections: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.combined: dict[int, torch.Tensor] = {}
        self.tail_topk: dict[int, torch.Tensor] = {}

    def remember_topk(self, layer_id: int, topk: torch.Tensor) -> None:
        # A stage's last layer has no following local checkpoint. Only retain a
        # second selection when both fit in the previous int64 selection budget.
        state = self.frozen.get(layer_id)
        if (
            state is not None
            and state.topk is not None
            and state.topk.dtype == topk.dtype == torch.int32
            and state.topk.shape == topk.shape
        ):
            self.tail_topk[layer_id] = topk

    def save(
        self, boundary: int, hidden: torch.Tensor, rt: V41Runtime, plan: V41CarryPlan
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = plan.latent_keys[0] if plan.latent_keys else None
        # Interior layers already keep the selection in their normal boundary state.
        self.tail_topk.pop(boundary - 1, None)
        if boundary not in self.frozen:
            self.frozen[boundary] = _FrozenState(
                rt.input_ids if plan.input_ids else None,
                rt.topk,
                rt.candidates if plan.candidates else None,
                {k: rt.index_k[k].detach() for k in plan.index_k_keys},
                key,
            )
        # Keep the original two-part BF16 rounding and the derivative through pre.
        # Store the two contiguous regions back to back. Splitting the flat
        # buffer avoids a full strided copy and two slice gradients on replay.
        pre = v41_pack_pre(rt.pre, hidden.dtype)
        packed = torch.cat((hidden.flatten(), pre.flatten())).view(*hidden.shape[:2], -1)
        return packed, rt.latent[key] if key is not None else None

    def restore(
        self, boundary: int, packed: torch.Tensor, latent: torch.Tensor | None, rt: V41Runtime
    ) -> torch.Tensor:
        state = self.frozen[boundary]
        rt.input_ids, rt.topk, rt.candidates = state.ids, state.topk, state.candidates
        rt.index_k = state.index_k.copy()
        rt.latent.clear()
        if state.latent_key is not None:
            if latent is None:
                raise RuntimeError("Missing V4.1 checkpoint KV tensor.")
            rt.latent[state.latent_key] = latent
        width = 2 * self.streams
        rows = packed.shape[0] * packed.shape[1]
        hidden, pre = packed.flatten().split((packed.numel() - rows * width, rows * width))
        rt.pre = v41_unpack_pre(pre.view(*packed.shape[:2], width), self.streams)
        return hidden.view(*packed.shape[:2], -1)
