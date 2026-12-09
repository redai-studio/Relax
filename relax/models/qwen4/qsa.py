# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared QSA visible forward with the existing R4 Triton-v2 backward.

Forward saves the actual FP32 output and natural-log LSE from serving. Backward
consumes those values through the native v2 delta/dQ/dKV launchers, with the
same frozen selection. No new attention kernels are defined here.
"""

from dataclasses import replace

import torch
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.qsa import QSACoreAttention
from megatron.core.utils import get_pg_size
from torch import Tensor

from relax.models.qwen4.quantization import fp4_kv_roundtrip


class _ServingQSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, slots, selection, plan, scale):
        from sglang.kernels.ops.attention.qsa_invariant import sparse_attention

        from relax.models.qwen3_8.ops import qsa_triton_v2

        out, output_fp32, lse = sparse_attention(q, k, v, slots, scale, aux=True)
        ctx.save_for_backward(q, k, v, output_fp32, lse)
        config = qsa_triton_v2._select_config(q.shape[-1], torch.cuda.get_device_capability(q.device), q.dtype)
        ctx.args = selection, plan, None, scale, config
        return out

    @staticmethod
    def backward(ctx, grad):
        from relax.models.qwen3_8.ops import qsa_triton_v2

        q, k, v, output_fp32, lse = ctx.saved_tensors
        grad = grad.contiguous()
        delta = torch.empty_like(lse)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        qsa_triton_v2.launch_delta(output_fp32, grad, delta)
        args = q, k, v, *ctx.args
        qsa_triton_v2.launch("dq", *args, lse=lse, do=grad, delta=delta, dq=dq)
        qsa_triton_v2.launch("dkv", *args, lse=lse, do=grad, delta=delta, dk=dk, dv=dv)
        return dq, dk, dv, None, None, None, None


def serving_qsa(q: Tensor, k: Tensor, v: Tensor, slots: Tensor, selection, plan, scale: float) -> Tensor:
    """THD Q/K/V and two representations of the same frozen R4 selection."""
    if selection.compress_ratio != 4 or selection.selected_bits is None:
        raise ValueError("Qwen4 shared QSA backward requires an R4 bitset selection")
    if q.shape[0] != plan.q_len or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("Qwen4 QSA plan and input geometry do not match")
    return _ServingQSA.apply(q.contiguous(), k.contiguous(), v.contiguous(), slots, selection, plan, scale)


def _selection_representations(selection, packed, budget: int):
    from relax.models.qwen3_8.ops.qsa_mixed_ops.bits_to_ids import bits_to_ids

    bounds = getattr(packed, "qsa_select_offsets_cpu", None)
    if bounds is None:
        bounds = getattr(packed, "cu_seqlens_q_cpu", None)
    rows = selection.positions.numel()
    if bounds is None or bounds[0] != 0 or bounds[-1] != rows:
        raise ValueError("Qwen4 QSA needs producer-owned host physical document boundaries")
    ratio = selection.compress_ratio
    if ratio != 4:
        raise NotImplementedError("Qwen4 shared QSA currently qualifies R4")
    max_length = max(end - start for start, end in zip(bounds, bounds[1:]))
    nbytes = max(1, ((max_length // ratio) + 7) // 8)
    ids, bits = selection.selected_ids, selection.selected_bits
    if bits is None:
        if ids is not None:
            ids = ids.reshape(rows, -1).to(torch.int32)
            valid = ids >= 0
            visible = (selection.positions.reshape(-1, 1) + 1) // ratio
            torch._assert_async(((ids >= -1) & (~valid | (ids < visible))).all(), "QSA IDs contain a future block")
            # Native top-k emits unique block IDs. Integer scatter sums their
            # disjoint bits exactly; it does not change the selected set.
            byte_ids = (ids // 8).clamp(0, nbytes - 1).long()
            values = torch.where(valid, 1 << (ids.clamp_min(0) % 8), 0).to(torch.int32)
            packed_bits = torch.zeros(rows, nbytes, device=ids.device, dtype=torch.int32)
            packed_bits.scatter_add_(1, byte_ids, values)
            bits = packed_bits.to(torch.uint8).reshape(-1)
        elif selection.all_selected:
            visible = (selection.positions.reshape(-1, 1) + 1) // ratio
            counts = (visible - torch.arange(nbytes, device=visible.device)[None] * 8).clamp(0, 8)
            bits = ((1 << counts) - 1).to(torch.uint8).reshape(-1)
        else:
            raise ValueError("QSA selection has neither bitsets nor selected IDs")
        selection = replace(
            selection,
            selected_bits=bits,
            bits_per_row=nbytes,
            bits_per_row_t=torch.tensor(nbytes, device=bits.device, dtype=torch.int64),
        )
    if ids is None:
        ids = bits_to_ids(
            selection.selected_bits.reshape(rows, selection.bits_per_row).contiguous(),
            selection.positions.reshape(-1).contiguous(),
            budget // ratio,
            ratio,
        )
    return replace(selection, selected_ids=ids)


class Qwen4SharedCoreAttention(QSACoreAttention):
    """Use the native selection and checkpoint interface, including all-
    selected rows."""

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        *,
        qsa_selection=None,
        qsa_index_query=None,
        qsa_compressed_key=None,
    ):
        from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes
        from relax.models.qwen3_8.ops.qsa_triton_v2 import build_plan

        if self.config.tensor_model_parallel_size != 1 or get_pg_size(self.pg_collection.cp) != 1:
            raise NotImplementedError("Qwen4 shared QSA currently qualifies TP1/CP1")
        if packed_seq_params is None or packed_seq_params.qkv_format != "thd" or query.ndim != 3:
            raise ValueError("Qwen4 shared QSA requires packed THD input")
        if attention_mask is not None or attention_bias is not None:
            raise NotImplementedError("Qwen4 shared QSA accepts document-local causal masking only")
        mask_type = self.attn_mask_type if attn_mask_type is None else attn_mask_type
        if mask_type not in (AttnMaskType.causal, AttnMaskType.padding_causal):
            raise NotImplementedError("Qwen4 shared QSA does not qualify noncausal attention")
        if self.config.attention_dropout != 0 or self.config.qsa_indexer_loss_coeff != 0:
            raise NotImplementedError("Qwen4 shared QSA requires zero dropout and frozen indexer loss")
        if qsa_index_query is not None or qsa_compressed_key is not None:
            raise NotImplementedError("Qwen4 shared QSA does not qualify indexer auxiliary training")
        selection = qsa_selection if qsa_selection is not None else self._selection
        if selection is None or selection.positions.shape != (1, query.shape[0]):
            raise ValueError("Qwen4 shared QSA needs its owning indexer's selection")
        selection = _selection_representations(
            selection,
            packed_seq_params,
            self.config.qsa_indexer_budget,
        )
        slots = token_routes(selection, 1, query.shape[0])[0]
        plan = build_plan(selection, key.shape[0])
        output = serving_qsa(
            query,
            fp4_kv_roundtrip(key).contiguous(),
            fp4_kv_roundtrip(value).contiguous(),
            slots,
            selection,
            plan,
            self.softmax_scale,
        )
        return output.reshape(query.shape[0], -1)
