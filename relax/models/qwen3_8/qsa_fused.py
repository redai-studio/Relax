# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Explicit selection of the fused QSA attention kernel.

Replaces the FlexAttention call, not the routing: the frozen indexer, the R=4
bitset and the 128x128 classifier are reused unchanged, so a run can be moved
back to the validated FlexAttention path by clearing the flag alone.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from megatron.core.transformer.experimental_attention_variant import qsa
from torch import Tensor, nn

from relax.models.qwen3_8 import qsa_cp, qsa_dispatch
from relax.models.qwen3_8.ops import qsa_fused_attention
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def backend():
    selected = Envs.RELAX_QWEN38_QSA_FUSED_ATTENTION
    if selected == "triton_v2":
        from relax.models.qwen3_8.ops import qsa_triton_v2

        return qsa_triton_v2
    if selected == "triton_v3":
        from relax.models.qwen3_8.ops import qsa_triton_v3

        return qsa_triton_v3
    return qsa_fused_attention if selected else None


def enable_output_replay(decoder: nn.Module, targets: list[nn.Module]) -> bool:
    """Reuse frozen routing and sparse outputs within checkpoints."""
    if (
        Envs.RELAX_QWEN38_QSA_FUSED_ATTENTION != "triton_v2"
        or not (Envs.RELAX_QWEN38_QSA_FUSED_SELECTOR or Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY)
        or Envs.RELAX_QWEN38_QSA_COMMUNITY_BACKEND
        or decoder.config.context_parallel_size != 1
        or decoder.config.attention_dropout != 0
        or decoder.config.qsa_indexer_loss_coeff != 0
        or any(
            not isinstance(target, qsa.QwenSparseSelfAttention)
            or target.core_attention.sparse_backend != "flex"
            or any(p.requires_grad for p in target.indexer.parameters())
            for target in targets
        )
    ):
        return False
    if not Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
        # Limit replay to the selected decoder chunks. In particular MTP
        # runs its original checkpoint, even when it also contains QSA.
        selected = {i for i, layer in enumerate(decoder.layers) if getattr(layer, "self_attention", None) in targets}

        def wrap(start: int, end: int, run: Callable) -> Callable:
            return qsa_cp._with_replay(run) if not selected.isdisjoint(range(start, end)) else run

        decoder._relax_activation_replay = wrap
        for target in targets:
            target.indexer._relax_replay_selection = True
    return True


def _fused_flex_forward(
    self: qsa.QSACoreAttention,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selection: Any,
    is_thd: bool,
) -> Tensor:
    """Single-rank QSA attention; CP local queries go through qsa_cp."""
    _backend = backend()
    if not is_thd and query.shape[1] != 1:
        return qsa_dispatch.block_flex(self, query, key, value, selection, is_thd)
    q, k, v = (x if is_thd else x.squeeze(1) for x in (query, key, value))
    if not _backend.supports(selection, q, k, self.sparse_backend):
        return qsa_dispatch.block_flex(self, query, key, value, selection, is_thd)
    plan = qsa_cp._cached("fused_plan", self, lambda: _backend.build_plan(selection, q.shape[0]))
    factory = getattr(self, "_relax_activation_outputs", None)
    kwargs = {}
    if factory is not None and qsa_cp._active_tape.get() is not None:
        kwargs["replay"] = qsa_cp._cached("fused_outputs", self, factory)
    output = _backend.qsa_fused_attention(q, k, v, selection, plan, None, self.softmax_scale, **kwargs)
    sequence_length, heads, width = output.shape
    if is_thd:
        return output.reshape(sequence_length, heads * width)
    return output.reshape(sequence_length, 1, heads * width)
