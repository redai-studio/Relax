# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.4 BF16 on Megatron's split DSA/FFN stack with stage-local recurrence."""

from contextlib import nullcontext
from copy import copy
from typing import Any

import torch
from megatron.bridge.models.glm5next.glm53flash_bridge import GLM53FlashModel
from megatron.bridge.models.glm_moe_dsa.glm5_hybrid import GLMHybridStack
from megatron.core import tensor_parallel
from megatron.core.tensor_parallel.mappings import all_to_all_hp2sp, all_to_all_sp2hp
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAttention,
    dsa_layout,
)
from megatron.core.transformer.experimental_attention_variant.dsa_logging import DSAIndexerLossLoggingHelper
from megatron.core.transformer.experimental_attention_variant.ops.tilelang_dsa import (
    run_fused_absorbed_sparse_attention,
    run_fused_qk_topk,
    run_fused_qk_topk_with_loss,
)
from megatron.core.utils import WrappedTensor, make_viewless_tensor
from torch import Tensor, nn

from relax.models.deepseekv41.ops.sparse_attention import sparse_attention
from relax.utils.env import Envs

from .loop import mrope_axes, packed_positions, run_loop, two_bank_indices


class PackedRotaryEmbedding(nn.Module):
    """Provide a per-token frequency table to both absorbed MLA and the indexer."""

    def get_rotary_seq_len(self, inference_context, decoder, hidden_states, config, packed_seq_params) -> Tensor:
        return packed_seq_params.glm_freqs

    def forward(self, freqs: Tensor, *, packed_seq: bool) -> Tensor:
        return freqs


class LoopAttention(DSAttention):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        split = Envs.RELAX_GLM54_DSA_QUERY_SPLIT and self.config.dsa_indexer_use_sparse_loss
        self.query_group = self.pg_collection.tp if split else None

    def _select_rows(
        self, query: Tensor, key: Tensor, packed: Any, x: Tensor, qr: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        group = self.query_group
        count = query.size(0) // group.size()
        start = group.rank() * count
        rows = slice(start, start + count)
        q, k, weights = self.indexer.forward_before_topk(x.detach(), qr.detach(), packed)
        coeff = self.config.dsa_indexer_loss_coeff
        block_size = getattr(self, "fused_indexer_block_size", 8192)
        if not self.training or not torch.is_grad_enabled() or not coeff:
            indices = run_fused_qk_topk(
                q[rows],
                k,
                weights[rows],
                self.index_topk,
                packed.glm_starts[rows],
                packed.glm_ends[rows],
                block_size,
                use_relu=self.config.dsa_indexer_scoring_relu,
            )
            return indices, None

        # Preserve the indexer's original dK accumulation blocks and TP teacher reduction.
        indices, loss = run_fused_qk_topk_with_loss(
            q,
            k,
            weights,
            self.index_topk,
            packed.glm_starts,
            packed.glm_ends,
            block_size,
            query=query.detach(),
            key=key.detach(),
            softmax_scale=self.softmax_scale,
            loss_coeff=coeff,
            pg_collection=self.pg_collection,
            query_valid_rows=packed.real_token_mask_q,
            calculate_per_token_loss=self.config.calculate_per_token_loss,
            use_relu=self.config.dsa_indexer_scoring_relu,
        )
        DSAIndexerLossLoggingHelper.save_loss_to_tracker(
            loss=loss, raw_loss=loss / coeff, layer_number=self.layer_number, num_layers=self.config.num_layers
        )
        return indices[:, rows].clone(), loss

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
        loss = None
        if packed.prefix_kv is None and not self.skip_topk:
            holder[self.layer_number], loss = self._select_rows(query, key, packed, kwargs["x"], kwargs["qr"])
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
            # Trade head shards for THD query rows. KV already spans the full sequence
            # and its sequence-parallel gather reduces dKV across TP in backward.
            rows, _, heads, dim = query.shape
            local_rows = rows // group.size()
            query = all_to_all_hp2sp(query.flatten(1), group).view(1, local_rows, -1, dim)
            latent = sparse_attention(
                query,
                key.view(1, -1, 1, dim),
                indices.view(1, local_rows, 1, -1).int(),
                self.softmax_scale,
                d_v=self.config.kv_lora_rank,
            )
            latent = all_to_all_sp2hp(latent.flatten(2).squeeze(0), group).view(rows, 1, heads, -1)
        out = torch.einsum("sbhc,hdc->sbhd", latent, kwargs["up_v_weight"]).flatten(2)
        if loss is not None:
            out = DSAIndexerLossAutoScaler.apply(out, loss)
        return out.squeeze(1) if kwargs["x"].ndim == 2 else out


class LoopStack(GLMHybridStack):
    def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.offload_inputs = Envs.RELAX_GLM54_CHECKPOINT_CPU_OFFLOAD
        owns_loop = config.pipeline_model_parallel_size == 1 or not (self.pre_process or self.post_process)
        self.loop_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, dtype=config.params_dtype) for _ in range(2 if owns_loop else 0)
        )
        for parameter in self.loop_gates.parameters():
            parameter.sequence_parallel = config.sequence_parallel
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
                    x, _ = self.layers[2 * index + offset](
                        hidden_states=x,
                        attention_mask=attention_mask,
                        packed_seq_params=state,
                        padding_mask=padding_mask,
                    )
                if start <= index < end and kv is None:
                    return x, state.first_kv
                return x

            if self.config.recompute_granularity == "full" and self.training:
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
