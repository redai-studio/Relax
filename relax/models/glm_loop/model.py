# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.4 BF16 on Megatron's split DSA/FFN stack with stage-local recurrence."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import copy
from typing import Any

import torch
from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
from megatron.bridge.models.glm_moe_dsa.glm5_hybrid import GLMHybridStack
from megatron.core import tensor_parallel
from megatron.core.models.common.embeddings import apply_rotary_pos_emb
from megatron.core.tensor_parallel.random import is_checkpointing
from megatron.core.transformer.experimental_attention_variant.absorbed_mla import AbsorbedMLASelfAttention
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAttention,
    dsa_layout,
)
from megatron.core.transformer.experimental_attention_variant.dsa_logging import DSAIndexerLossLoggingHelper
from megatron.core.transformer.experimental_attention_variant.dsa_masking import sort_topk_by_index
from megatron.core.transformer.experimental_attention_variant.ops.indexer import lighting_indexer
from megatron.core.transformer.experimental_attention_variant.ops.tilelang_dsa import (
    run_fused_absorbed_sparse_attention,
    run_fused_qk_topk,
)
from megatron.core.transformer.experimental_attention_variant.ops.tilelang_indexer_loss import (
    SparseIndexerKLLoss,
    sparse_indexer_target_interface,
)
from megatron.core.utils import WrappedTensor, make_viewless_tensor
from torch import Tensor, nn

from relax.models.deepseekv41.ops.sparse_attention import sparse_attention

from .loop import mrope_axes, packed_positions, routing_columns, run_loop, two_bank_indices


class _LocalIndexerScores(torch.autograd.Function):
    """Score local query rows and preserve the full indexer's BF16 dK accumulation boundaries."""

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        weights: Tensor,
        indices: Tensor,
        starts: Tensor,
        ends: Tensor,
        group: torch.distributed.ProcessGroup,
        block: int,
        relu: bool,
    ) -> Tensor:
        ctx.save_for_backward(q, k, weights, indices)
        ctx.group, ctx.block, ctx.relu = group, block, relu
        logits, _ = lighting_indexer(q, k, weights, starts, ends, indices.size(1), topk_indices=indices, use_relu=relu)
        return logits

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        from megatron.core.transformer.experimental_attention_variant.ops.tilelang_indexer_bwd import (
            _canonical_topk,
            _get_indexer_bwd_kernel,
        )

        q, k, weights, indices = ctx.saved_tensors
        topk = _canonical_topk(indices.size(1))
        pad = topk - indices.size(1)
        if pad:
            indices = torch.nn.functional.pad(indices, (0, pad), value=-1)
            grad = torch.nn.functional.pad(grad, (0, pad))
        kernel = _get_indexer_bwd_kernel(q.size(1), q.size(2), topk, use_relu=ctx.relu)
        dq = torch.empty_like(q)
        dw = torch.empty_like(weights)
        block = ctx.block
        # A local shard can straddle two of the original query blocks. The
        # standard wrapper casts dK to BF16 before returning, too early for TP.
        dk = k.new_zeros(((k.size(0) + block - 1) // block, *k.shape), dtype=torch.float32)
        start = ctx.group.rank() * q.size(0)
        stop = start + q.size(0)
        for i in range(start // block, (stop - 1) // block + 1):
            rows = slice(max(i * block - start, 0), min((i + 1) * block, stop) - start)
            kernel(q[rows], k, weights[rows], indices[rows], grad[rows].contiguous(), dq[rows], dw[rows], dk[i])
        torch.distributed.all_reduce(dk, group=ctx.group)
        # The checkpoint's original autograd graph visits blocks in reverse.
        grad_k = dk[-1].to(k.dtype)
        for i in reversed(range(dk.size(0) - 1)):
            grad_k.add_(dk[i].to(k.dtype))
        return dq, grad_k, dw, None, None, None, None, None, None


class PackedRotaryEmbedding(nn.Module):
    """Provide a per-token frequency table to both absorbed MLA and the indexer."""

    def get_rotary_seq_len(self, inference_context, decoder, hidden_states, config, packed_seq_params) -> Tensor:
        return packed_seq_params.glm_freqs

    def forward(self, freqs: Tensor, *, packed_seq: bool) -> Tensor:
        return freqs


class LoopSelfAttention(AbsorbedMLASelfAttention):
    """Run projections and sparse attention on the same sequence-parallel rows."""

    def forward(
        self, hidden_states: Tensor, attention_mask: Tensor | None, *, packed_seq_params: Any, **kwargs: Any
    ) -> tuple[Tensor, Tensor | None]:
        # Gathered projections cost more than exchanging activations on short packs.
        if not self.training or self.core_attention.query_group is None or packed_seq_params.glm_freqs.size(0) <= 4096:
            return super().forward(hidden_states, attention_mask, packed_seq_params=packed_seq_params, **kwargs)

        from megatron.core.tensor_parallel.layers import GatheredWeightLinear

        group = self.tp_group
        config = self.config
        q_down, _ = self.linear_q_down_proj(hidden_states)
        kv_down, _ = self.linear_kv_down_proj(hidden_states)
        qr = self.q_layernorm(q_down.squeeze(1))
        kv, k_rope = kv_down.squeeze(1).split((config.kv_lora_rank, config.qk_pos_emb_head_dim), dim=-1)
        q = GatheredWeightLinear.apply(qr, self.linear_q_up_proj.weight, group, "column")
        q, q_rope = q.view(q.size(0), -1, self.q_head_dim).split((config.qk_head_dim, config.qk_pos_emb_head_dim), -1)

        # The VLM has already indexed the absolute image and text positions.
        freqs = packed_seq_params.glm_freqs.chunk(group.size())[group.rank()]

        def rotate(x: Tensor) -> Tensor:
            return apply_rotary_pos_emb(
                x.unsqueeze(1), freqs, config, cp_group=self.pg_collection.cp, mla_rotary_interleaved=True
            ).squeeze(1)

        kv = torch.cat((self.kv_layernorm(kv), rotate(k_rope.unsqueeze(1)).squeeze(1)), dim=-1)
        key = tensor_parallel.gather_from_sequence_parallel_region(kv, group=group).unsqueeze(1)
        k_up, v_up = self._get_kv_up_weights()
        k_up = tensor_parallel.gather_from_sequence_parallel_region(k_up.contiguous(), group=group)
        v_up = tensor_parallel.gather_from_sequence_parallel_region(v_up.contiguous(), group=group)
        query = torch.cat((torch.einsum("shd,hdc->shc", q, k_up), rotate(q_rope)), dim=-1)
        out = self.core_attention(
            query,
            key,
            attention_mask=attention_mask,
            x=hidden_states,
            qr=qr,
            up_v_weight=v_up,
            packed_seq_params=packed_seq_params,
            local_queries=True,
        )
        return GatheredWeightLinear.apply(out, self.linear_proj.weight, group, "row"), None


class _SparseMLA(torch.autograd.Function):
    """Preserve FlashMLA slot order and compact only the cuDNN backward input."""

    @staticmethod
    def forward(ctx: Any, query: Tensor, key: Tensor, indices: Tensor, scale: float) -> tuple[Tensor, Tensor]:
        from flash_mla import flash_mla_sparse_fwd

        q = query.squeeze(0).contiguous()
        kv = key.squeeze(1).contiguous()
        slots = indices.squeeze(0).int().contiguous()
        # SM90 consumes two 64-key blocks per iteration, including on short THD batches.
        if pad := -slots.size(-1) % 128:
            slots = torch.nn.functional.pad(slots, (0, pad), value=-1)
        out, _, lse = flash_mla_sparse_fwd(q, kv, slots.unsqueeze(1), scale, d_v=512, attn_sink=None)
        ctx.save_for_backward(q, kv, slots, out, lse)
        ctx.scale = scale
        ctx.mark_non_differentiable(lse)
        ctx.set_materialize_grads(False)
        return out.unsqueeze(0), lse

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor, _grad_lse: None) -> tuple[Tensor, Tensor, None, None]:
        from megatron.core.transformer.experimental_attention_variant.dsa_cudnn_kernels import (
            _compact_valid_topk_indices,
            _run_sparse_attention_backward,
        )

        q, kv, slots, out, lse = ctx.saved_tensors
        # The second pass appends valid local keys even after invalid prefix slots.
        indices, lengths = _compact_valid_topk_indices(slots)
        rows, heads, width = q.shape
        dq, dkv = _run_sparse_attention_backward(
            q_flat=q,
            kv_flat=kv.squeeze(1),
            attn_sink=q.new_full((heads,), -torch.inf, dtype=torch.float32),
            global_idxs=indices.clamp_min_(0),
            out_flat=out,
            lse=lse,
            topk_length=lengths,
            softmax_scale=ctx.scale,
            sq=rows,
            b=1,
            num_heads=heads,
            d=width,
            skv=kv.size(0),
            grad_output=grad_output.contiguous(),
        )
        return dq.transpose(0, 1), dkv.unsqueeze(1), None, None


class LoopAttention(DSAttention):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        per_token_kl = self.config.calculate_per_token_loss and self.config.dsa_indexer_use_sparse_loss
        split = getattr(self.config, "_relax_training", False) and per_token_kl
        self.query_group = self.pg_collection.tp if split else None
        self.cudnn_backward = False
        if split and torch.cuda.get_device_capability()[0] == 9:
            try:
                from cudnn import DSA
                from flash_mla import flash_mla_sparse_fwd
            except ImportError:
                return
            self.cudnn_backward = callable(flash_mla_sparse_fwd) and hasattr(DSA, "sparse_attention_backward_wrapper")

    def _select_rows(
        self, query: Tensor, key: Tensor, packed: Any, x: Tensor, qr: Tensor
    ) -> tuple[Tensor, Tensor, Tensor] | None:
        group = self.query_group
        count = query.size(1)
        start = group.rank() * count
        rows = slice(start, start + count)
        q, k, weights = self.indexer.forward_before_topk(x.detach(), qr.detach(), packed)
        coeff = self.config.dsa_indexer_loss_coeff
        block_size = getattr(self, "fused_indexer_block_size", 8192)
        relu = self.config.dsa_indexer_scoring_relu
        holder = self._get_index_share_topk_holder(packed)
        if self.layer_number not in holder:
            holder[self.layer_number] = run_fused_qk_topk(
                q[rows],
                k,
                weights[rows],
                self.index_topk,
                packed.glm_starts[rows],
                packed.glm_ends[rows],
                block_size,
                use_relu=relu,
            )
        if not self.training or not torch.is_grad_enabled() or not coeff:
            return None

        # Only the KL teacher needs key order. Reordering attention slots during
        # checkpoint replay can change BF16 outputs and the following expert routes.
        indices = holder[self.layer_number][0]
        logits = _LocalIndexerScores.apply(
            tensor_parallel.scatter_to_sequence_parallel_region(q[:, 0], group=group),
            k[:, 0].contiguous(),
            tensor_parallel.scatter_to_sequence_parallel_region(weights[:, 0].float(), group=group),
            indices,
            packed.glm_starts[rows],
            packed.glm_ends[rows],
            group,
            block_size,
            relu,
        )
        indices, logits = sort_topk_by_index(indices, indices >= 0, sk=k.size(0), topk_scores=logits)
        # Align only the KL inputs. Attention and the second pass share the original slots.
        if pad := -indices.size(-1) % 256:
            indices = torch.nn.functional.pad(indices, (0, pad), value=-1)
            logits = torch.nn.functional.pad(logits, (0, pad))
        valid = (indices >= 0) & packed.real_token_mask_q[rows, None]
        return indices.masked_fill(~valid, -1), logits, valid

    def _indexer_loss(
        self, query: Tensor, key: Tensor, lse: Tensor | None, indices: Tensor, logits: Tensor, valid: Tensor
    ) -> Tensor:
        coeff = self.config.dsa_indexer_loss_coeff
        if lse is None:
            target = sparse_indexer_target_interface(query, key, indices, self.softmax_scale)
        else:
            from .indexer import indexer_target

            target = indexer_target(query, key, indices, lse, self.softmax_scale)
        kl = SparseIndexerKLLoss.apply(target, logits, valid)
        loss = tensor_parallel.reduce_from_tensor_model_parallel_region(kl, group=self.query_group) * coeff
        DSAIndexerLossLoggingHelper.save_loss_to_tracker(
            loss=loss, raw_loss=loss / coeff, layer_number=self.layer_number, num_layers=self.config.num_layers
        )
        return loss

    def forward(self, query: Tensor, key: Tensor, *, packed_seq_params: Any, **kwargs: Any) -> Tensor:
        packed = packed_seq_params
        group = self.query_group
        if packed.prefix_kv is None:
            packed.first_kv = key
            if group is None:
                return super().forward(query, key, packed_seq_params=packed, **kwargs)
        else:
            key = torch.cat((packed.prefix_kv, key))

        query, _ = dsa_layout.ensure_sbhd(query, "query")
        key, _ = dsa_layout.ensure_sbhd(key, "key")
        holder = self._get_index_share_topk_holder(packed)
        selection = None
        lse = None
        local_queries = kwargs.get("local_queries", False)
        if group is not None:
            rows, _, heads, dim = query.shape
            if local_queries:
                local_rows = rows
                query = query.transpose(0, 1)
            else:
                local_rows = rows // group.size()
                query = tensor_parallel.all_to_all_hp2sp(query.flatten(1), group).view(1, local_rows, -1, dim)
            if packed.prefix_kv is None and not self.skip_topk:
                selection = self._select_rows(query, key, packed, kwargs["x"], kwargs["qr"])
        indices = holder[self.source_layer]
        if packed.prefix_kv is not None:
            row_start = group.rank() * indices.size(1) if group is not None else 0
            indices = two_bank_indices(indices, packed.glm_starts, packed.glm_window, row_start)
        if group is None:
            latent = run_fused_absorbed_sparse_attention(
                query, key, indices, self.softmax_scale, self.config.kv_lora_rank
            )
            if latent is None:
                raise RuntimeError("GLM-5.4 requires TileLang absorbed sparse attention")
        else:
            if self.cudnn_backward:
                latent, lse = _SparseMLA.apply(query, key, indices, self.softmax_scale)
            else:
                latent = sparse_attention(
                    query,
                    key.view(1, -1, 1, dim),
                    indices.view(1, local_rows, 1, -1).int(),
                    self.softmax_scale,
                    d_v=self.config.kv_lora_rank,
                )
            if local_queries:
                latent = latent.transpose(0, 1)
            else:
                latent = tensor_parallel.all_to_all_sp2hp(latent.flatten(2).squeeze(0), group).view(rows, 1, heads, -1)
        out = torch.einsum("sbhc,hdc->sbhd", latent, kwargs["up_v_weight"]).flatten(2)
        if selection is not None:
            loss = self._indexer_loss(query[0].detach(), key[:, 0, 0].detach(), lse, *selection)
            out = DSAIndexerLossAutoScaler.apply(out, loss)
        return out.squeeze(1) if kwargs["x"].ndim == 2 else out


@contextmanager
def replay_moe_tail(hidden: Tensor) -> Iterator[None]:
    """Keep the GLM Flash expert adjoints without caching a discarded checkpoint output."""
    from megatron.core.transformer.moe.fused_a2a import _combine_scope

    # The checkpoint ends in a residual add. Its derivative does not use the
    # combined value. Shared experts add in place, so use a writable buffer.
    output = hidden.new_zeros((hidden.shape[0], hidden.shape[-1]))
    token = _combine_scope.set((deque([output]), True))
    try:
        yield
    finally:
        _combine_scope.reset(token)


class LoopStack(GLMHybridStack):
    def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.offload_inputs = getattr(config, "_relax_offload_inputs", False)
        self.replay_experts = getattr(config, "_relax_moe_reuse", False)
        owns_loop = config.pipeline_model_parallel_size == 1 or not (self.pre_process or self.post_process)
        self.loop_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, dtype=config.params_dtype) for _ in range(2 if owns_loop else 0)
        )
        for parameter in self.loop_gates.parameters():
            parameter.sequence_parallel = config.sequence_parallel
        # A checkpoint replays pass two before pass one. Each execution needs its own
        # microbatch cursor even though both calls use the same expert weights.
        for layer in self.layers[1::2]:
            router = getattr(layer.mlp, "router", None)
            replay = getattr(router, "routing_replay", None)
            if replay is not None:
                columns = routing_columns(
                    router.layer_number // 2 - 1,
                    config.loop_prelude_layers,
                    config.loop_layers,
                    config.num_layers // 2,
                )
                router.routing_replay_bindings = tuple(
                    (col, replay if i == 0 else type(replay)()) for i, col in enumerate(columns)
                )
        for layer in self.layers[::2]:
            attention = layer.self_attention
            attention.rotary_pos_emb = PackedRotaryEmbedding()
            if attention.core_attention.indexer is not None:
                attention.core_attention.indexer.rotary_pos_emb = PackedRotaryEmbedding()

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None,
        *,
        packed_seq_params: Any,
        padding_mask: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        if not self.pre_process:
            hidden_states = self.input_tensor
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()
        start = self.config.loop_prelude_layers if self.pre_process else 0
        end = start + self.config.loop_layers if self.loop_gates else start
        packed = copy(packed_seq_params)
        # The holder belongs to this microbatch, including its checkpoint replays.
        packed._dsa_index_share_topk_holder = {}

        def block(index: int, hidden: Tensor, prefix: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
            def forward_block(x: Tensor, kv: Tensor | None) -> Tensor | tuple[Tensor, Tensor]:
                state = copy(packed)
                state.prefix_kv = kv
                for offset in (0, 1):
                    layer = self.layers[2 * index + offset]
                    if offset == 1:
                        router = getattr(layer.mlp, "router", None)
                        bindings = getattr(router, "routing_replay_bindings", None)
                        if bindings:
                            router.routing_replay = bindings[int(kv is not None)][1]
                    replay = self.replay_experts and offset == 1 and is_checkpointing() and torch.is_grad_enabled()
                    with replay_moe_tail(x) if replay else nullcontext():
                        x, _ = layer(
                            hidden_states=x,
                            attention_mask=attention_mask,
                            packed_seq_params=state,
                            padding_mask=padding_mask,
                        )
                if start <= index < end and kv is None:
                    return x, state.first_kv
                return x

            if self.config.recompute_granularity == "full" and self.training:
                if getattr(self.config, "moe_enable_ultraep", False):
                    from megatron.core.transformer.moe.ultra_ep import with_checkpoint_placements

                    forward_block = with_checkpoint_placements(forward_block)
                # Only checkpoint inputs (hidden and first-pass KV) survive until replay.
                context = torch.autograd.graph.save_on_cpu(pin_memory=True) if self.offload_inputs else nullcontext()
                with context:
                    return tensor_parallel.checkpoint(forward_block, False, hidden, prefix)
            return forward_block(hidden, prefix)

        for index in range(start):
            hidden_states = block(index, hidden_states)
        hidden_states = run_loop(hidden_states, self.loop_gates, range(start, end), block)
        for index in range(end, len(self.layers) // 2):
            hidden_states = block(index, hidden_states)
        if self.post_process:
            return self.final_norm(hidden_states)
        return make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)


class GlmLoopModel(GLM53FlashModel):
    def __init__(self, config: Any, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.register_buffer("axes", torch.tensor(mrope_axes(config.mrope_section)), persistent=False)

    def forward(
        self,
        input_ids: Tensor,
        *args: Any,
        packed_seq_params: Any,
        image_grid_thw: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        packed = copy(packed_seq_params)
        cu = packed.cu_seqlens_q_padded
        if cu is None:
            cu = packed.cu_seqlens_q
        rows = torch.arange(input_ids.numel(), device=input_ids.device, dtype=torch.int32)
        # Indexer KL has its own backward path, independent of the SFT label mask.
        packed.real_token_mask_q = rows < (0 if packed.is_dummy else packed.num_valid_tokens)
        packed.glm_starts = cu[torch.bucketize(rows, cu[1:], right=True).clamp_max(cu.numel() - 2)]
        packed.glm_ends = rows + 1
        packed.glm_window = self.config.loop_swa_window
        positions = packed_positions(
            input_ids, packed.glm_starts, image_grid_thw, self.config.image_token_id, self.config.spatial_merge_size
        )
        dims = torch.arange(self.axes.numel(), device=rows.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.config.rotary_base ** (dims / self.axes.numel()))
        freqs = positions.index_select(1, self.axes).float() * inv_freq
        packed.glm_freqs = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]
        return super().forward(input_ids, *args, packed_seq_params=packed, image_grid_thw=image_grid_thw, **kwargs)
