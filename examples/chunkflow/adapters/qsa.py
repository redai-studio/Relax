# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Replay native QSA prefixes, optionally consuming native Top-K IDs with
CuTe."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any

import torch
import torch.nn.functional as F

from examples.chunkflow.adapters import prefix
from examples.chunkflow.runtime import UNIT_ATTR, ChunkflowRuntime


def validate(module: Any) -> None:
    prefix.validate(module)
    core = module.core_attention
    if f"{type(core).__module__}.{type(core).__qualname__}" != (
        "megatron.core.transformer.experimental_attention_variant.qsa.QSACoreAttention"
    ):
        raise NotImplementedError("Native QSA prefix replay requires the exact Megatron QSACoreAttention")
    if getattr(module.config, "qsa_indexer_loss_coeff", 0):
        raise NotImplementedError("Native QSA prefix replay does not support Stage-2 indexer auxiliary loss")
    if core.sparse_backend not in ("flex", "dense_masked", "id_sparse"):
        raise NotImplementedError("Native QSA prefix replay requires flex, dense_masked or id_sparse")
    if core.sparse_backend == "id_sparse":
        for name, expected in (
            ("RELAX_QWEN38_QSA_COMMUNITY_BACKEND", "mixed"),
            ("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "cute"),
            ("RELAX_QWEN38_QSA_SELECTOR_BACKEND", "torch"),
        ):
            if os.environ.get(name, "") != expected:
                raise NotImplementedError(f"ChunkFlow native-ID attention requires {name}={expected}")
    if f"{type(module.indexer).__module__}.{type(module.indexer).__qualname__}" != (
        "megatron.core.transformer.experimental_attention_variant.qsa.QSAIndexer"
    ):
        raise NotImplementedError("Native QSA prefix replay requires the exact Megatron QSAIndexer")
    for name in (
        "RELAX_QWEN38_QSA_FUSED_SELECTOR",
        "RELAX_QWEN38_QSA_FUSED_ATTENTION",
        "RELAX_QWEN38_QSA_FIXED_POOL",
        "RELAX_QWEN38_QSA_TP_SELECTOR",
        "RELAX_QWEN38_RETAIN_QSA_ATTENTION",
        "RELAX_QWEN38_QSA_CPU_LAYOUT",
        "RELAX_QWEN38_QSA_LOCAL_QUERY",
        "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY",
        "RELAX_QWEN38_QSA_SPARSE_BLOCKMASK",
        "RELAX_QWEN38_QSA_MIXED_PRESERVE_BITS_SELECTOR",
        "RELAX_QWEN38_QSA_CP",
        "RELAX_QWEN38_QSA_ROUTED_QKV",
    ):
        if os.environ.get(name, "0") not in ("", "0"):
            raise NotImplementedError(f"Native QSA prefix replay requires {name}=0")
    if (
        "forward" in module.__dict__
        or "forward" in core.__dict__
        or "_id_sparse_forward" in core.__dict__
        or any(
            name in module.indexer.__dict__
            for name in ("forward", "_pool_keys", "_select_blocks", "_select_mixed_packed_ids")
        )
    ):
        raise NotImplementedError("Patched QSA forward requires a separate adapter")


def install(module: Any, chunk_size: int, runtime: ChunkflowRuntime) -> Callable[[], None]:
    del chunk_size
    original = module.forward
    original_pool = module.indexer._pool_keys
    original_select = module.indexer._select_blocks
    signature = inspect.signature(original)
    parent_length: ContextVar[int | None] = ContextVar("chunkflow_qsa_parent_length", default=None)
    selection_layout: ContextVar[Any] = ContextVar("chunkflow_qsa_selection_layout", default=None)
    prefix_call: ContextVar[prefix.PrefixCall | None] = ContextVar("chunkflow_qsa_prefix_call", default=None)
    use_ids = module.core_attention.sparse_backend == "id_sparse"

    @wraps(original_pool)
    def pool_keys(raw_keys: Any, doc_ids: Any, positions: Any, max_doc_len: int) -> Any:
        # Native top-k tie ordering can change with the score width. Preserve
        # the parent pack's block axis, including its masked future blocks.
        return original_pool(raw_keys, doc_ids, positions, parent_length.get() or max_doc_len)

    @wraps(original_select)
    def select_blocks(
        q: torch.Tensor,
        pooled_keys: torch.Tensor,
        block_valid: torch.Tensor,
        doc_ids: torch.Tensor,
        positions: torch.Tensor,
        uniform_doc_len: int | None = None,
        output_format: str = "bits",
    ) -> tuple[torch.Tensor, bool]:
        layout = selection_layout.get()
        if layout is None:
            return original_select(q, pooled_keys, block_valid, doc_ids, positions, uniform_doc_len, output_format)
        cu, segments = layout
        # Restore the selector's original rows AND columns. TopK ties and the
        # native GEMM/tile choice depend on both dimensions and document count.
        rows = torch.cat(
            [torch.arange(cu[s.seq_id], cu[s.seq_id] + s.prefix + s.length, device=q.device) for s in segments]
        )
        docs = torch.tensor([s.seq_id for s in segments], device=q.device)
        full_q = q.new_zeros((cu[-1], *q.shape[1:])).index_copy_(0, rows, q[: rows.numel()])
        full_keys = pooled_keys.new_zeros((len(cu) - 1, *pooled_keys.shape[1:]))
        full_keys.index_copy_(0, docs, pooled_keys[: len(segments)])
        lengths = torch.tensor([b - a for a, b in zip(cu[:-1], cu[1:])], device=q.device)
        full_docs = torch.repeat_interleave(torch.arange(len(cu) - 1, device=q.device), lengths, output_size=cu[-1])
        starts = torch.tensor(cu[:-1], device=q.device)
        full_positions = torch.arange(cu[-1], device=q.device) - starts[full_docs]
        full_valid = torch.arange(pooled_keys.shape[1], device=q.device)[None, :] < (
            lengths[:, None] // module.indexer.compress_ratio
        )
        selected, all_selected = original_select(
            full_q,
            full_keys,
            full_valid,
            full_docs.to(doc_ids.dtype),
            full_positions.to(positions.dtype),
            None,
            output_format=output_format,
        )
        # Padding documents never contribute to loss or real-token attention.
        selected = selected.index_select(0, rows)
        if output_format == "ids":
            padding = q.shape[0] - selected.shape[0]
            # F.pad(..., 0) also copies: avoid another prefix-sized ID transfer
            # for the aligned long-document chunks used by the 1M recipe.
            if padding:
                selected = F.pad(selected, (0, 0, 0, padding), value=-1)
            return selected, all_selected
        return prefix.pad(selected, q.shape[0]), all_selected

    if use_ids:
        original_mixed = module.indexer._select_mixed_packed_ids
        original_sparse = module.core_attention._id_sparse_forward

        @wraps(original_mixed)
        def select_packed_ids(
            q: torch.Tensor,
            raw_keys: torch.Tensor,
            doc_ids: torch.Tensor,
            positions: torch.Tensor,
            rotary_pos_emb: torch.Tensor,
            packed_seq_params: Any,
            max_doc_len: int,
            is_absolute_mrope: bool,
            stage2_physical_cu: torch.Tensor | None = None,
        ) -> Any:
            if selection_layout.get() is None:
                return original_mixed(
                    q,
                    raw_keys,
                    doc_ids,
                    positions,
                    rotary_pos_emb,
                    packed_seq_params,
                    max_doc_len,
                    is_absolute_mrope,
                    stage2_physical_cu,
                )
            # MCore normally sends packed IDs (even a single document plus
            # alignment padding) to a different router. Use its rectangular
            # native pool/norm/RoPE and torch.topk branch instead. Stage-2 is
            # rejected at installation, so no differentiable compact pool is needed.
            indexer = module.indexer
            pooled, block_positions, block_valid = indexer._pool_keys(raw_keys, doc_ids, positions, max_doc_len)
            docs, blocks, dim = pooled.shape
            if blocks:
                pooled = indexer.k_layernorm(pooled.reshape(-1, dim))
                if is_absolute_mrope and rotary_pos_emb.shape[0] == q.shape[0]:
                    cu = packed_seq_params.cu_seqlens_q_padded
                    if cu is None:
                        cu = packed_seq_params.cu_seqlens_q
                    starts = cu[:-1].to(device=block_positions.device, dtype=torch.long)
                    ends = cu[1:].to(device=block_positions.device, dtype=torch.long)
                    block_positions = (block_positions + starts[:, None]).clamp_max(ends[:, None] - 1)
                pooled = indexer._rope_at_positions(pooled, rotary_pos_emb, block_positions.reshape(-1))
                pooled = pooled.view(docs, blocks, dim)
            selected, all_selected = indexer._select_blocks(
                q.detach(), pooled, block_valid, doc_ids, positions, output_format="ids"
            )
            return selected, all_selected, pooled, None, None

        @wraps(original_sparse)
        def sparse_forward(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            selection: Any,
            is_thd: bool,
        ) -> torch.Tensor:
            call = prefix_call.get()
            if call is None:
                return original_sparse(query, key, value, selection, is_thd)
            if not is_thd or selection.selected_ids is None or selection.compress_ratio != 4:
                raise ValueError("ChunkFlow CuTe attention requires THD native IDs with 4-token blocks")
            from relax.models.qwen3_8.ops.qsa_cute.adapter import sparse_attention

            # Only current-unit outputs survive call.restore. Drop historical
            # queries before building CuTe metadata; retain every prefix K/V and
            # its autograd edge so future chunks still contribute history gradients.
            start, end = call.logical_tokens - call.unit_tokens, call.logical_tokens
            positions = torch.arange(start, end, device=query.device, dtype=torch.long)
            output = sparse_attention(
                query[start:end].unsqueeze(0).contiguous(),
                key.unsqueeze(0).contiguous(),
                value.unsqueeze(0).contiguous(),
                selection.selected_ids[start:end].unsqueeze(0).contiguous(),
                call.packed.qsa_select_offsets_cpu,
                module.core_attention.softmax_scale,
                positions,
            ).reshape(end - start, -1)
            return torch.cat(
                (
                    output.new_zeros(start, output.shape[1]),
                    output,
                    output.new_zeros(query.shape[0] - end, output.shape[1]),
                )
            )

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        packed = bound.arguments.get("packed_seq_params")
        if getattr(packed, UNIT_ATTR, None) is None:
            return original(*args, **kwargs)
        maximum = getattr(packed, prefix.MAX_LENGTH_ATTR, None)
        if not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("QSA prefix replay requires the parent pack's maximum physical document length")
        cu = getattr(packed, prefix.PARENT_CU_ATTR, None)
        segments = [s for c in getattr(packed, UNIT_ATTR).chunks for s in c.segments]
        if (
            not isinstance(cu, tuple)
            or len(cu) < 2
            or cu[0] != 0
            or any(not isinstance(value, int) for value in cu)
            or any(a >= b for a, b in zip(cu[:-1], cu[1:]))
            or max(b - a for a, b in zip(cu[:-1], cu[1:])) != maximum
            or any(s.seq_id >= len(cu) - 1 or s.prefix + s.length > cu[s.seq_id + 1] - cu[s.seq_id] for s in segments)
        ):
            raise ValueError("QSA prefix replay requires producer-owned parent physical boundaries")
        for name in (
            "attention_mask",
            "attention_bias",
            "key_value_states",
            "inference_context",
            "inference_params",
            "rotary_pos_cos",
            "rotary_pos_sin",
            "rotary_pos_cos_sin",
            "sequence_len_offset",
        ):
            if bound.arguments.get(name) is not None:
                raise NotImplementedError(f"Native QSA prefix replay does not accept {name}")
        call = prefix.build(module, bound.arguments["hidden_states"], packed, runtime, "qsa")
        bound.arguments.update(
            hidden_states=call.hidden,
            packed_seq_params=call.packed,
            rotary_pos_emb=call.rotary(
                bound.arguments.get("rotary_pos_emb"),
                absolute=getattr(module.config, "mrope_section", None) is not None,
            ),
        )
        token = parent_length.set(maximum)
        layout_token = selection_layout.set((cu, segments))
        call_token = prefix_call.set(call)
        try:
            output, bias = original(*bound.args, **bound.kwargs)
        finally:
            parent_length.reset(token)
            selection_layout.reset(layout_token)
            prefix_call.reset(call_token)
        return call.restore(output), bias

    module.indexer._pool_keys = pool_keys
    module.indexer._select_blocks = select_blocks
    if use_ids:
        module.indexer._select_mixed_packed_ids = select_packed_ids
        module.core_attention._id_sparse_forward = sparse_forward
    module.forward = forward

    def undo() -> None:
        del module.forward
        del module.indexer._pool_keys
        del module.indexer._select_blocks
        if use_ids:
            del module.indexer._select_mixed_packed_ids
            del module.core_attention._id_sparse_forward

    return undo
