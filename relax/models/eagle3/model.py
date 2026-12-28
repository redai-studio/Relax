# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-layer EAGLE-3 draft model.

The module mirrors the tensor contract used by the SGLang EAGLE3 worker so an
exported draft asset can be loaded directly: a 2x-wide attention input formed by
concatenating the normalized token embedding and the normalized hidden state,
an auxiliary-feature projection ``fc``, and a standard Llama MLP.

The draft architecture and recurrent attention follow the EAGLE-3 reference
design as implemented in ASpec (Apache-2.0, derived from TorchSpec, MIT).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from relax.models.eagle3.config import Eagle3DraftConfig


def _build_rope(
    head_dim: int,
    max_position_embeddings: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_position_embeddings, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    cos = torch.cat((cos, cos), dim=-1).to(x.dtype)
    sin = torch.cat((sin, sin), dim=-1).to(x.dtype)
    return (x * cos) + (_rotate_half(x) * sin)


def _repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    batch, kv_heads, seq_len, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, kv_heads, groups, seq_len, head_dim)
    return x.reshape(batch, kv_heads * groups, seq_len, head_dim)


class Eagle3RMSNorm(nn.Module):
    """RMSNorm used by the draft backbone and the fused loss path."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states_f32 = hidden_states.to(torch.float32)
        variance = hidden_states_f32.pow(2).mean(-1, keepdim=True)
        hidden_states_f32 = hidden_states_f32 * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states_f32.to(input_dtype)


class Eagle3Attention(nn.Module):
    """Multi-head attention with recurrent per-depth KV cache.

    Deeper TTT depths attend causally over the current sequence and add the
    pointwise key/value terms accumulated by earlier depths, matching the
    reference EAGLE-3 training recursion.
    """

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        input_size = self.hidden_size * 2
        self.q_proj = nn.Linear(input_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(input_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(input_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        cos, sin = _build_rope(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_keys: torch.Tensor | None = None,
        cache_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape
        query_states = (
            self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        prior_depths = 0 if cache_keys is None else cache_keys.shape[2]
        positions = position_ids + prior_depths
        query_states = _apply_rotary(query_states, self.rope_cos, self.rope_sin, positions)
        key_states = _apply_rotary(key_states, self.rope_cos, self.rope_sin, positions)

        key_states = _repeat_kv(key_states, self.num_key_value_groups)
        value_states = _repeat_kv(value_states, self.num_key_value_groups)

        if cache_keys is None:
            cache_keys = key_states.unsqueeze(2)
            cache_values = value_states.unsqueeze(2)
        else:
            cache_keys = torch.cat((cache_keys, key_states.unsqueeze(2)), dim=2)
            cache_values = torch.cat((cache_values, value_states.unsqueeze(2)), dim=2)

        cache_depths = cache_keys.shape[2]
        base_keys = cache_keys[:, :, 0]
        base_values = cache_values[:, :, 0]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(query_states, base_keys.transpose(2, 3)) * scale
        row_has_valid: torch.Tensor | None = None
        if attention_mask is None:
            causal = torch.full(
                (seq_len, seq_len),
                torch.finfo(hidden_states.dtype).min,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ).triu(1)
            scores = scores + causal[None, None, :, :]
        else:
            additive = attention_mask.to(dtype=scores.dtype)
            scores = scores + additive
            allowed = additive > (torch.finfo(additive.dtype).min / 2)
            row_has_valid = allowed.any(dim=-1, keepdim=True)
        for depth in range(1, cache_depths):
            depth_keys = cache_keys[:, :, depth]
            extra_score = (query_states * depth_keys).sum(-1, keepdim=True) * scale
            scores = torch.cat((scores, extra_score), dim=-1)

        weights = torch.softmax(scores.float(), dim=-1).to(query_states.dtype)
        if row_has_valid is not None:
            weights = weights * row_has_valid.to(dtype=weights.dtype)
        attn_output = torch.matmul(weights[..., :seq_len], base_values)
        for depth in range(1, cache_depths):
            depth_weight = weights[..., seq_len + depth - 1]
            attn_output = attn_output + depth_weight[..., None] * cache_values[:, :, depth]

        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output), cache_keys, cache_values


class Eagle3MLP(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3DecoderLayer(nn.Module):
    """Draft layer fusing the token embedding with the recurrent hidden state."""

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        self.self_attn = Eagle3Attention(config)
        self.mlp = Eagle3MLP(config)
        self.hidden_norm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.input_layernorm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_keys: torch.Tensor | None = None,
        cache_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        combined = torch.cat(
            (self.input_layernorm(input_emb), self.hidden_norm(hidden_states)),
            dim=-1,
        )
        attn_output, cache_keys, cache_values = self.self_attn(
            combined,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache_keys=cache_keys,
            cache_values=cache_values,
        )
        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, cache_keys, cache_values


class Eagle3DraftModel(nn.Module):
    """EAGLE-3 draft model without the TTT loss wrapper."""

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        if not isinstance(config, Eagle3DraftConfig):
            raise TypeError(f"Expected Eagle3DraftConfig, got {type(config).__name__}")
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.midlayer = Eagle3DecoderLayer(config)
        self.fc = nn.Linear(
            config.target_hidden_size * config.num_aux_hidden_states,
            config.hidden_size,
            bias=False,
        )
        if config.fc_norm:
            self.fc_norm: nn.ModuleList | None = nn.ModuleList(
                [
                    Eagle3RMSNorm(config.target_hidden_size, config.rms_norm_eps)
                    for _ in range(config.num_aux_hidden_states)
                ]
            )
        else:
            self.fc_norm = None
        self.norm = Eagle3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.norm_output = config.norm_output

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expected_size = self.fc.in_features
        if hidden_states.size(-1) != expected_size:
            raise ValueError(
                f"Target hidden states size mismatch: {hidden_states.size(-1)} != expected: {expected_size}"
            )
        if self.fc_norm is not None:
            chunks = hidden_states.chunk(self.config.num_aux_hidden_states, dim=-1)
            hidden_states = torch.cat(
                [norm(chunk) for norm, chunk in zip(self.fc_norm, chunks, strict=True)],
                dim=-1,
            )
        projected = F.linear(
            hidden_states.to(torch.float32),
            self.fc.weight.to(torch.float32),
            None if self.fc.bias is None else self.fc.bias.to(torch.float32),
        )
        return projected.to(self.fc.weight.dtype)

    def backbone(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_keys: torch.Tensor | None = None,
        cache_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.midlayer(
            input_emb=input_embeds,
            hidden_states=hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache_keys=cache_keys,
            cache_values=cache_values,
        )

    def next_depth_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states) if self.norm_output else hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden_states))

    def get_lm_head_params(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        return self.norm.weight, self.lm_head.weight, self.norm.variance_epsilon
