# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared QSA visible forward with the existing R4 Triton-v2 backward.

Forward saves the actual FP32 output and natural-log LSE from serving. Backward
consumes those values through the native v2 delta/dQ/dKV launchers, with the
same frozen selection. No new attention kernels are defined here.
"""

from dataclasses import replace

import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.qsa import QSACoreAttention, QSAIndexer
from megatron.core.utils import get_pg_size
from torch import Tensor

from relax.models.qwen4.quantization import fp4_kv_roundtrip


class _ServingQSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, slots, selection, plan, scale, query_ids):
        from sglang.kernels.ops.attention.qsa_invariant import sparse_attention

        from relax.models.qwen3_8.ops import qsa_triton_v2

        out, output_fp32, lse = sparse_attention(q, k, v, slots, scale, aux=True)
        ctx.save_for_backward(q, k, v, output_fp32, lse)
        config = qsa_triton_v2._select_config(q.shape[-1], torch.cuda.get_device_capability(q.device), q.dtype)
        ctx.args = selection, plan, query_ids, scale, config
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
        return dq, dk, dv, None, None, None, None, None


def serving_qsa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    slots: Tensor,
    selection,
    plan,
    scale: float,
    query_ids: Tensor | None = None,
) -> Tensor:
    """THD Q/K/V and two representations of the same frozen R4 selection."""
    if selection.compress_ratio != 4 or selection.selected_bits is None:
        raise ValueError("Qwen4 shared QSA backward requires an R4 bitset selection")
    if q.shape[0] != plan.q_len or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("Qwen4 QSA plan and input geometry do not match")
    return _ServingQSA.apply(q.contiguous(), k.contiguous(), v.contiguous(), slots, selection, plan, scale, query_ids)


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

        cp_group = self.pg_collection.cp
        cp_size = get_pg_size(cp_group)
        if self.config.tensor_model_parallel_size != 1 or cp_size not in (1, 2):
            raise NotImplementedError("Qwen4 shared QSA requires TP1/CP1-or-2")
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
        global_rows = query.shape[0] * cp_size
        if selection is None or selection.positions.shape != (1, global_rows):
            raise ValueError("Qwen4 shared QSA needs its owning indexer's selection")
        selection = _selection_representations(
            selection,
            packed_seq_params,
            self.config.qsa_indexer_budget,
        )
        query_ids = None
        if cp_size > 1:
            from megatron.core.ssm.mamba_context_parallel import (
                _thd_partitioned_indices,
                _undo_attention_load_balancing,
            )
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            cu = packed_seq_params.cu_seqlens_q_padded
            if cu is None:
                cu = packed_seq_params.cu_seqlens_q
            query_ids = _thd_partitioned_indices(cu, global_rows, cp_size, torch.distributed.get_rank(cp_group))
            if query_ids.numel() != query.shape[0]:
                raise ValueError("Qwen4 local QSA query rows do not match packed CP ownership")
            kv_heads = key.shape[-2]
            kv = gather_from_sequence_parallel_region(
                torch.cat((key, value), dim=-2),
                tensor_parallel_output_grad=True,
                group=cp_group,
            )
            kv = _undo_attention_load_balancing(kv, cp_size, packed_seq_params)
            key, value = kv.split(kv_heads, dim=-2)
        slots = token_routes(selection, 1, global_rows, query_ids=query_ids)[0]
        plan = build_plan(selection, key.shape[0], query_ids=query_ids)
        output = serving_qsa(
            query,
            fp4_kv_roundtrip(key).contiguous(),
            fp4_kv_roundtrip(value).contiguous(),
            slots,
            selection,
            plan,
            self.softmax_scale,
            query_ids,
        )
        return output.reshape(query.shape[0], -1)


@torch.no_grad()
def serving_indexer_ids(q: Tensor, keys: Tensor, positions: Tensor, ratio: int, topk: int) -> Tensor:
    """Select document-local blocks with serving's score and tie-break
    programs."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill
    from sglang.srt.layers.attention.qsa.qsa_indexer import _qsa_prefill_row_chunk_size

    if not envs.SGLANG_QSA_DETERMINISTIC_TOPK.get():
        raise ValueError("Qwen4 shared indexer requires deterministic SGLang TopK")
    if not q.is_cuda or keys.device != q.device or positions.device != q.device:
        raise ValueError("Qwen4 shared indexer requires queries, keys and positions on the same CUDA device")
    if q.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        raise ValueError("Qwen4 shared indexer requires BF16 queries and keys")
    rows, blocks = q.shape[0], keys.shape[0]
    if rows == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=q.device)
    ends = ((positions + 1) // ratio).clamp_max(blocks).to(torch.int32)
    if blocks <= topk:
        ids = torch.arange(topk, device=q.device, dtype=torch.int32)
        return torch.where(ids[None] < ends[:, None], ids[None], -1)
    starts = torch.zeros_like(ends)
    selected = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
    chunk = _qsa_prefill_row_chunk_size(rows, blocks, q.shape[1])
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        logits = qsa_mqa_prefill(q[start:stop], keys[:, None], starts[start:stop], ends[start:stop])
        selected[start:stop] = qsa_fast_topk(logits, starts[start:stop], ends[start:stop], topk)
        del logits
    return selected


def _pool_qsa_keys(raw_keys: Tensor, starts: Tensor) -> Tensor:
    """Sum four keys in FP32 order and round once, as in SGLang."""
    pooled = raw_keys.index_select(0, starts).float()
    for offset in (1, 2, 3):
        pooled.add_(raw_keys.index_select(0, starts + offset))
    return pooled.mul_(0.25).to(raw_keys.dtype)


class Qwen4SharedIndexer(QSAIndexer):
    """Keep native parameters, pooling, RoPE and replay; share score
    selection."""

    def forward(self, *args, **kwargs):
        if get_pg_size(self.pg_collection.cp) == 1:
            return super().forward(*args, **kwargs)
        from relax.models.qwen3_8.qsa_cp import _cached

        self._check_shared_selection()

        def build():
            # The native CP path reconstructs full document metadata and calls
            # our shared selector. The mixed dispatch ahead of it is CP1-only.
            with torch.no_grad():
                return QSAIndexer._relax_native_forward(self, *args, **kwargs)

        return _cached("indexer", self, build)

    def _check_shared_selection(self) -> None:
        if self.config.tensor_model_parallel_size != 1 or get_pg_size(self.pg_collection.cp) not in (1, 2):
            raise NotImplementedError("Qwen4 shared indexer requires TP1/CP1-or-2")
        if self.config.qsa_indexer_loss_coeff != 0 or any(p.requires_grad for p in self.parameters()):
            raise NotImplementedError("Qwen4 shared indexer requires frozen parameters and zero auxiliary loss")

    def _pool_keys(self, raw_keys, doc_ids, positions, max_doc_len):
        # Non-packed inputs have uniform documents. Packed multi-document
        # selection is handled separately below.
        self._check_shared_selection()
        if self.compress_ratio != 4 or max_doc_len <= 0 or raw_keys.shape[0] % max_doc_len:
            raise ValueError("Qwen4 uniform QSA pooling expects complete document boundaries and R4")
        docs = raw_keys.shape[0] // max_doc_len
        local = torch.arange(max_doc_len // 4, device=raw_keys.device) * 4
        block_positions = local.expand(docs, -1)
        starts = torch.arange(docs, device=raw_keys.device)[:, None] * max_doc_len + local
        pooled = _pool_qsa_keys(raw_keys, starts.flatten())
        return (
            pooled.view(docs, local.numel(), raw_keys.shape[-1]),
            block_positions,
            torch.ones_like(block_positions, dtype=torch.bool),
        )

    def _select_mixed_packed_ids(
        self,
        q: Tensor,
        raw_keys: Tensor,
        doc_ids: Tensor,
        positions: Tensor,
        rotary_pos_emb: Tensor,
        packed_seq_params: PackedSeqParams,
        max_doc_len: int,
        is_absolute_mrope: bool,
        stage2_physical_cu: Tensor | None = None,
    ) -> tuple[Tensor, bool, Tensor, Tensor, Tensor]:
        self._check_shared_selection()
        if stage2_physical_cu is not None:
            raise NotImplementedError("Qwen4 shared indexer does not qualify auxiliary Stage-2 selection")
        bounds = getattr(packed_seq_params, "qsa_select_offsets_cpu", None)
        if bounds is None:
            bounds = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
        if bounds is None or bounds[0] != 0 or bounds[-1] != q.shape[0]:
            raise ValueError("Qwen4 shared indexer requires producer-owned host document boundaries")
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        if len(bounds) != cu.numel():
            raise ValueError("Qwen4 indexer host and device document layouts disagree")
        if self.compress_ratio != 4:
            raise ValueError("Qwen4 shared QSA pooling requires R4")
        counts = ((cu[1:] - cu[:-1]) // 4).to(device=raw_keys.device, dtype=torch.int32)
        prefix = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
        rows = torch.arange(raw_keys.shape[0] // 4, dtype=torch.int32, device=raw_keys.device)
        block_doc = torch.searchsorted(prefix[1:], rows, right=True).clamp_max(len(bounds) - 2)
        block_valid = rows < prefix[-1]
        block_relative = torch.where(block_valid, rows - prefix[block_doc], 0)
        starts = cu[:-1].to(device=raw_keys.device, dtype=torch.long)
        block_starts = torch.where(block_valid, starts[block_doc] + block_relative.long() * 4, 0)
        pooled = _pool_qsa_keys(raw_keys, block_starts).masked_fill_(~block_valid[:, None], 0)
        if pooled.numel():
            pooled = self.k_layernorm(pooled)
            rope_positions = block_relative.long() * self.compress_ratio
            if is_absolute_mrope and rotary_pos_emb.shape[0] == q.shape[0]:
                rope_positions = rope_positions + starts[block_doc]
            rope_positions = torch.where(block_valid, rope_positions, torch.zeros_like(rope_positions))
            pooled = self._rope_at_positions(
                pooled, rotary_pos_emb, rope_positions.clamp_max(rotary_pos_emb.shape[0] - 1)
            )
        host_counts = [(stop - start) // self.compress_ratio for start, stop in zip(bounds, bounds[1:])]
        torch._assert_async(
            (counts == torch.tensor(host_counts, device=counts.device, dtype=counts.dtype)).all(),
            "Qwen4 indexer compact pool disagrees with host document boundaries",
        )
        selected = torch.empty((q.shape[0], self.block_topk), dtype=torch.int32, device=q.device)
        offset = 0
        for start, stop, count in zip(bounds, bounds[1:], host_counts):
            selected[start:stop] = serving_indexer_ids(
                q[start:stop],
                pooled[offset : offset + count],
                positions[start:stop],
                self.compress_ratio,
                self.block_topk,
            )
            offset += count
        return selected, max_doc_len // self.compress_ratio <= self.block_topk, pooled, prefix, block_starts

    def _select_blocks(
        self,
        q: Tensor,
        pooled_keys: Tensor,
        block_valid: Tensor,
        doc_ids: Tensor,
        positions: Tensor,
        uniform_doc_len: int | None = None,
        output_format: str = "bits",
    ) -> tuple[Tensor, bool]:
        self._check_shared_selection()
        docs, blocks, _ = pooled_keys.shape
        if docs != 1 and uniform_doc_len is None:
            raise NotImplementedError("Qwen4 packed multi-document selection requires the selected-ID path")
        length = q.shape[0] if docs == 1 else uniform_doc_len
        if length * docs != q.shape[0]:
            raise ValueError("Qwen4 uniform indexer layout does not cover the queries")
        if output_format not in ("ids", "bits"):
            raise ValueError(f"Unsupported Qwen4 selection format: {output_format}")
        selected = torch.empty((q.shape[0], self.block_topk), dtype=torch.int32, device=q.device)
        for doc in range(docs):
            start, stop = doc * length, (doc + 1) * length
            count = min(blocks, length // self.compress_ratio)
            torch._assert_async(
                block_valid[doc, :count].all(), "Qwen4 uniform indexer contains invalid complete blocks"
            )
            selected[start:stop] = serving_indexer_ids(
                q[start:stop],
                pooled_keys[doc, :count],
                positions[start:stop],
                self.compress_ratio,
                self.block_topk,
            )
        all_selected = length // self.compress_ratio <= self.block_topk
        if output_format == "ids":
            return selected, all_selected
        nbytes = (blocks + 1 + 7) // 8
        byte_ids = (selected.clamp_min(0) // 8).clamp_max(nbytes - 1).long()
        values = torch.where(selected >= 0, 1 << (selected.clamp_min(0) % 8), 0).to(torch.int32)
        bits = torch.zeros((q.shape[0], nbytes), dtype=torch.int32, device=q.device)
        bits.scatter_add_(1, byte_ids, values)
        return bits.to(torch.uint8), all_selected
