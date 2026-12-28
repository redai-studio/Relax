# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Gemma-4 core attention that survives the packed (THD) backward.

TE's cuDNN FusedAttention emits NaN gradients in the THD backward on gemma-4's
sliding layers. The forward is bit-identical to the unpacked run, so the defect
is that kernel's backward alone; the originating layer varies between otherwise
identical runs. Upstream report (context-parallel variant of the same failure):
https://github.com/NVIDIA/TransformerEngine/issues/2186

Ported from THUDM/slime ``slime_plugins/models/gemma4.py::SDPACoreAttention``.

Dispatch, CP == 1 only:

    thd + cu_seqlens + head_dim <= 256  -> flash_attn_varlen_func, window (sw-1, 0)
    thd + cu_seqlens + head_dim  > 256  -> per-sub-sequence causal SDPA by default
    thd + cu_seqlens + head_dim  > 256  -> chunked FlexAttention when explicitly enabled
    thd without cu_seqlens              -> raises
    sbhd                                -> raises
"""

import re
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


logger = get_logger(__name__)


_FLEX_BLOCK_SIZE = 128
_FLEX_QUERY_CHUNK_SIZE = 32768
_FLEX_KERNEL_OPTIONS = {
    "BACKEND": "TRITON",
    "ROWS_GUARANTEED_SAFE": True,
    "BLOCKS_ARE_CONTIGUOUS": True,
    "fwd_BLOCK_M": 32,
    "fwd_BLOCK_N": 16,
    "fwd_num_stages": 2,
    "fwd_num_warps": 4,
}


@lru_cache(maxsize=1)
def _get_compiled_flex_attention() -> Callable[..., torch.Tensor]:
    from torch.nn.attention.flex_attention import flex_attention

    compiled = torch.compile(flex_attention, fullgraph=True, dynamic=True)

    def run(*args, **kwargs) -> torch.Tensor:
        # Packed block counts specialize size-0/1 dimensions. Scope the larger
        # variant budget to this opt-in call; importing the model changes no
        # process-wide Dynamo defaults. Compilation happens on invocation.
        with torch._dynamo.config.patch(recompile_limit=max(torch._dynamo.config.recompile_limit, 64)):
            return compiled(*args, **kwargs)

    return run


def _ordered_block_indices(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_blocks = mask.sum(dim=-1, dtype=torch.int32)[None, None].contiguous()
    indices = torch.argsort(mask.to(torch.int32), dim=-1, descending=True, stable=True)
    return num_blocks, indices.to(torch.int32)[None, None].contiguous()


@lru_cache(maxsize=16)
def _causal_block_mask(
    device: torch.device,
    query_length: int,
    key_length: int,
    query_offset: int,
) -> "BlockMask":
    """Build a causal block mask without scanning every token pair."""
    from torch.nn.attention.flex_attention import BlockMask

    num_query_blocks = (query_length + _FLEX_BLOCK_SIZE - 1) // _FLEX_BLOCK_SIZE
    num_key_blocks = (key_length + _FLEX_BLOCK_SIZE - 1) // _FLEX_BLOCK_SIZE
    query_starts = torch.arange(num_query_blocks, device=device) * _FLEX_BLOCK_SIZE
    query_ends = torch.clamp(query_starts + _FLEX_BLOCK_SIZE, max=query_length) - 1
    key_starts = torch.arange(num_key_blocks, device=device) * _FLEX_BLOCK_SIZE
    key_ends = torch.clamp(key_starts + _FLEX_BLOCK_SIZE, max=key_length) - 1

    full = key_ends[None, :] <= query_offset + query_starts[:, None]
    possible = key_starts[None, :] <= query_offset + query_ends[:, None]
    partial_num, partial_indices = _ordered_block_indices(possible & ~full)
    full_num, full_indices = _ordered_block_indices(full)

    def causal_mask(_batch, _head, query_index, key_index):
        return key_index <= query_index + query_offset

    return BlockMask.from_kv_blocks(
        partial_num,
        partial_indices,
        full_num,
        full_indices,
        BLOCK_SIZE=_FLEX_BLOCK_SIZE,
        mask_mod=causal_mask,
        seq_lengths=(query_length, key_length),
    )


_GEMMA4_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def gemma4_layer_index(param_name: str) -> int | None:
    """Extract the 0-based layer index from a Gemma-4 HF parameter name."""
    match = _GEMMA4_LAYER_INDEX_RE.search(param_name)
    return int(match.group(1)) if match is not None else None


def gemma4_is_sliding_layer(config, layer_index: int) -> bool | None:
    """Return whether 0-based ``layer_index`` is a sliding-window layer.

    MoE providers encode the pattern in ``interleaved_attn_pattern`` (either a
    per-layer sequence of ``"sliding_attention"`` / ``"full_attention"``
    strings or a ``(local_count, full_count)`` pair); Dense providers encode it
    in ``window_attn_skip_freq`` alongside ``window_size``. Returns ``None``
    when pattern metadata is absent or ``layer_index`` is out of range.
    """
    layer_number = layer_index + 1
    pattern = getattr(config, "interleaved_attn_pattern", None)
    if pattern:
        if isinstance(pattern[0], str):
            return pattern[layer_index] == "sliding_attention" if 0 <= layer_index < len(pattern) else None
        if len(pattern) == 2 and not isinstance(pattern[0], bool) and not isinstance(pattern[1], bool):
            local_count = int(pattern[0])
            full_count = int(pattern[1])
            cycle = local_count + full_count
            if cycle > 0:
                return (layer_index % cycle) < local_count
            return None
        return bool(pattern[layer_index]) if 0 <= layer_index < len(pattern) else None
    if not getattr(config, "window_size", None):
        return None
    skip_freq = getattr(config, "window_attn_skip_freq", None)
    if isinstance(skip_freq, (list, tuple)):
        if not (0 <= layer_index < len(skip_freq)):
            return None
        layer_type = skip_freq[layer_index]
        return layer_type == "sliding_attention" if isinstance(layer_type, str) else bool(layer_type)
    if skip_freq is None:
        return True
    if isinstance(skip_freq, int) and skip_freq > 0:
        return layer_number % skip_freq != 0
    return None


def gemma4_omits_v_proj(mapping, megatron_module) -> bool | None:
    """Return whether a Gemma-4 QKV mapping omits ``v_proj``
    (``attention_k_eq_v`` on a non-sliding layer), ``False`` when V is
    independent or not Gemma-4 QKV, or ``None`` if Gemma-4 ``attention_k_eq_v``
    is enabled but the layer type cannot be resolved."""
    if type(mapping).__name__ not in ("_Gemma4QKVMapping", "_Gemma4DenseQKVMapping"):
        return False
    config = mapping._get_config(megatron_module)
    if not getattr(config, "attention_k_eq_v", False):
        return False
    names = getattr(mapping, "hf_param", None)
    if not isinstance(names, dict) or not isinstance(names.get("q"), str):
        return None
    layer_index = gemma4_layer_index(names["q"])
    if layer_index is None:
        return None
    is_sliding = gemma4_is_sliding_layer(config, layer_index)
    if is_sliding is None:
        return None
    return not is_sliding


def _is_sliding_layer(config, layer_number: int) -> bool:
    """Is this 1-based layer a sliding-window layer?"""
    if not getattr(config, "window_size", None):
        return False
    return bool(gemma4_is_sliding_layer(config, layer_number - 1))


def _vision_block_mask(
    groups: torch.Tensor,
    query_length: int,
    query_offset: int,
    window_left: int,
) -> "BlockMask":
    """HF sliding-window AND (causal OR same-image), at block granularity.

    Global layers remain causal. Image groups can reveal future image tokens,
    but cannot reveal keys older than the sliding window (Transformers 5.16).
    Only O((T/128)^2) coarse blocks and O(T) metadata are allocated.
    """
    from torch.nn.attention.flex_attention import BlockMask

    if query_offset % _FLEX_BLOCK_SIZE:
        raise ValueError("Gemma4 vision query chunks must start at a block boundary")
    block_size = _FLEX_BLOCK_SIZE
    key_length = groups.numel()
    device = groups.device
    q_starts = torch.arange((query_length + block_size - 1) // block_size, device=device) * block_size + query_offset
    q_ends = torch.clamp(q_starts + block_size - 1, max=query_offset + query_length - 1)
    k_starts = torch.arange((key_length + block_size - 1) // block_size, device=device) * block_size
    k_ends = torch.clamp(k_starts + block_size - 1, max=key_length - 1)

    padded = F.pad(groups, (0, (-key_length) % block_size), value=-1).reshape(-1, block_size)
    block_min = torch.where(padded >= 0, padded, torch.iinfo(groups.dtype).max).amin(-1)
    block_max = padded.amax(-1)
    # Query chunks are block-aligned; the last block may be partial.
    q_blocks = q_starts // block_size
    same_image_possible = (block_max[q_blocks, None] >= block_min[None, :]) & (
        block_max[None, :] >= block_min[q_blocks, None]
    )
    same_image_full = (
        (padded.amin(-1)[q_blocks, None] >= 0)
        & (padded.amin(-1)[q_blocks, None] == block_max[q_blocks, None])
        & (padded.amin(-1)[None, :] == block_max[None, :])
        & (block_max[q_blocks, None] == block_max[None, :])
    )
    possible = k_starts[None, :] <= q_ends[:, None]
    full = k_ends[None, :] <= q_starts[:, None]
    possible = possible | same_image_possible
    full = full | same_image_full
    if window_left >= 0:
        possible = possible & (k_ends[None, :] >= q_starts[:, None] - window_left)
        full = full & (k_starts[None, :] >= q_ends[:, None] - window_left)
    partial_num, partial_indices = _ordered_block_indices(possible & ~full)
    full_num, full_indices = _ordered_block_indices(full)

    def mask_mod(_batch, _head, query_index, key_index):
        q = query_index + query_offset
        # Flex can evaluate rounded block lanes; clamp metadata reads and mask them out.
        q_group = groups[torch.clamp(q, max=key_length - 1)]
        k_group = groups[torch.clamp(key_index, max=key_length - 1)]
        causal = key_index <= q
        allowed = causal | ((q_group >= 0) & (q_group == k_group))
        if window_left >= 0:
            allowed = allowed & (q - key_index <= window_left)
        return (query_index < query_length) & (key_index < key_length) & allowed

    return BlockMask.from_kv_blocks(
        partial_num,
        partial_indices,
        full_num,
        full_indices,
        BLOCK_SIZE=_FLEX_BLOCK_SIZE,
        mask_mod=mask_mod,
        seq_lengths=(query_length, key_length),
    )


def _window_pair(window_size) -> tuple:
    """Normalise gemma-4's two window conventions to flash-attn's ``(left,
    right)``.

    Dense stores the inclusive pair, MoE the raw span. Do not subtract from the
    dense tuple -- the -1 is already baked in and doing it twice shifts the
    window by a token.
    """
    if not window_size:
        return (-1, -1)
    if isinstance(window_size, int):
        return (window_size - 1, 0)
    return tuple(window_size)


class Gemma4CoreAttention(nn.Module):
    """Drop-in replacement for TEDotProductAttention on gemma-4 dense
    layers."""

    def __init__(
        self,
        config,
        layer_number: int,
        attn_mask_type=None,
        attention_type: str = "self",
        attention_dropout: float | None = None,
        softmax_scale: float | None = None,
        **kwargs,
    ):
        super().__init__()
        # Megatron/TE hand core_attention a moving set of kwargs; accept and drop.
        del kwargs
        self.config = config
        self.layer_number = layer_number
        self.attention_type = attention_type
        # gemma-4 sets softmax_scale to 1.0, not head_dim**-0.5, because the query
        # is pre-scaled upstream. Do not "fix" it -- doing so made per-layer
        # divergence go 0.25 -> 14.6.
        self.softmax_scale = softmax_scale if softmax_scale is not None else getattr(config, "softmax_scale", None)
        self.dropout_p = config.attention_dropout if attention_dropout is None else attention_dropout
        self.is_sliding = _is_sliding_layer(config, layer_number)
        self.window_size = _window_pair(getattr(config, "window_size", None)) if self.is_sliding else (-1, -1)
        self.force_flex_global = not self.is_sliding and Envs.RELAX_GEMMA4_FORCE_FLEX_GLOBAL

    def _scale(self, head_dim: int) -> float:
        return self.softmax_scale if self.softmax_scale is not None else head_dim**-0.5

    # ---------------- THD ----------------

    def _thd_flash(self, query, key, value, cu_seqlens, max_seqlen: int):
        """head_dim <= 256: flash-attn's variable-length kernel, replacing
        cuDNN FusedAttention."""
        from flash_attn import flash_attn_varlen_func

        cu = cu_seqlens.to(torch.int32)
        out = flash_attn_varlen_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=self.dropout_p if self.training else 0.0,
            softmax_scale=self._scale(query.shape[2]),
            causal=True,
            window_size=self.window_size,
        )
        return out.reshape(query.shape[0], -1)

    def _thd_sdpa_per_subseq(self, query, key, value, boundaries):
        """head_dim > 256 (gemma-4's global layers), which flash-attn cannot
        take.

        Loops sub-sequences rather than materialising a [T, T] block-diagonal
        mask.
        """
        n_q, head_dim = query.shape[1], query.shape[2]
        n_kv = key.shape[1]
        scale = self._scale(head_dim)
        out = torch.empty(query.shape[0], n_q * head_dim, dtype=query.dtype, device=query.device)
        for s, e in zip(boundaries, boundaries[1:]):
            o = F.scaled_dot_product_attention(
                query[s:e].unsqueeze(0).transpose(1, 2),
                key[s:e].unsqueeze(0).transpose(1, 2),
                value[s:e].unsqueeze(0).transpose(1, 2),
                dropout_p=self.dropout_p if self.training else 0.0,
                scale=scale,
                is_causal=True,
                enable_gqa=(n_q != n_kv),
            )
            out[s:e] = o.transpose(1, 2).reshape(e - s, -1)
        return out

    def _thd_flex_per_subseq(self, query, key, value, boundaries):
        """Memory-efficient global attention for packed long sequences."""
        if self.training and self.dropout_p:
            raise NotImplementedError("Gemma4 global FlexAttention requires attention dropout to be zero")

        from torch.nn.attention.flex_attention import flex_attention

        outputs = []
        scale = self._scale(query.shape[2])
        enable_gqa = query.shape[1] != key.shape[1]
        attention_fn = _get_compiled_flex_attention() if query.is_cuda else flex_attention
        for start, end in zip(boundaries, boundaries[1:]):
            sample_key = key[start:end]
            sample_value = value[start:end]
            for query_start in range(0, end - start, _FLEX_QUERY_CHUNK_SIZE):
                query_end = min(query_start + _FLEX_QUERY_CHUNK_SIZE, end - start)
                query_chunk = query[start + query_start : start + query_end]
                block_mask = _causal_block_mask(
                    query.device,
                    query_end - query_start,
                    query_end,
                    query_start,
                )
                output = attention_fn(
                    query_chunk.unsqueeze(0).transpose(1, 2),
                    sample_key[:query_end].unsqueeze(0).transpose(1, 2),
                    sample_value[:query_end].unsqueeze(0).transpose(1, 2),
                    block_mask=block_mask,
                    scale=scale,
                    enable_gqa=enable_gqa,
                    kernel_options=_FLEX_KERNEL_OPTIONS,
                )
                outputs.append(output.transpose(1, 2).reshape(query_end - query_start, -1))
        return torch.cat(outputs, dim=0)

    def _thd_vision_flex(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        boundaries: list[int],
        groups: torch.Tensor,
    ) -> torch.Tensor:
        if self.training and self.dropout_p:
            raise NotImplementedError("Gemma4 image FlexAttention requires attention dropout to be zero")
        from torch.nn.attention.flex_attention import flex_attention

        outputs = []
        attention_fn = _get_compiled_flex_attention() if query.is_cuda else flex_attention
        options = {
            k: v for k, v in _FLEX_KERNEL_OPTIONS.items() if k not in {"BLOCKS_ARE_CONTIGUOUS", "ROWS_GUARANTEED_SAFE"}
        }
        for start, end in zip(boundaries, boundaries[1:]):
            sample_groups = groups[start:end]
            for query_start in range(0, end - start, _FLEX_QUERY_CHUNK_SIZE):
                query_end = min(query_start + _FLEX_QUERY_CHUNK_SIZE, end - start)
                mask = _vision_block_mask(
                    sample_groups,
                    query_end - query_start,
                    query_start,
                    self.window_size[0],
                )
                output = attention_fn(
                    query[start + query_start : start + query_end].unsqueeze(0).transpose(1, 2),
                    key[start:end].unsqueeze(0).transpose(1, 2),
                    value[start:end].unsqueeze(0).transpose(1, 2),
                    block_mask=mask,
                    scale=self._scale(query.shape[2]),
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=options,
                )
                outputs.append(output.transpose(1, 2).reshape(query_end - query_start, -1))
        return torch.cat(outputs, dim=0)

    # ---------------- entry ----------------

    def forward(
        self,
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        packed_seq_params=None,
        **kwargs,
    ):
        cp_size = getattr(self.config, "context_parallel_size", 1) or 1
        if cp_size > 1:
            raise NotImplementedError(
                "Gemma4CoreAttention does not implement context parallelism. slime's CP path "
                "relies on its own zig-zag CP layout, which is not Relax's convention; porting "
                "it unverified would silently compute the wrong attention. Run with "
                "--context-parallel-size 1, or implement CP against Relax's cp_utils first."
            )

        if query.dim() == 3:  # thd: [T, np, hn]
            cu_seqlens = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
            if cu_seqlens is not None:
                groups = getattr(packed_seq_params, "gemma4_vision_group_ids", None)
                if groups is not None and self.is_sliding:
                    boundaries = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
                    if boundaries is None:
                        boundaries = cu_seqlens.detach().cpu().tolist()
                    return self._thd_vision_flex(query, key, value, boundaries, groups)
                if query.shape[2] <= 256:
                    max_seqlen = packed_seq_params.max_seqlen_q
                    if max_seqlen is None:
                        raise ValueError("packed_seq_params.max_seqlen_q is required for Gemma4 flash attention")
                    return self._thd_flash(query, key, value, cu_seqlens, max_seqlen)
                boundaries = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
                if boundaries is None:
                    # PackedSeqParams built outside Relax's data path. Copy once.
                    boundaries = cu_seqlens.detach().cpu().tolist()
                if self.force_flex_global:
                    return self._thd_flex_per_subseq(query, key, value, boundaries)
                return self._thd_sdpa_per_subseq(query, key, value, boundaries)
            raise NotImplementedError(
                "Gemma4CoreAttention requires packed THD inputs with cu_seqlens. "
                "Treating THD input without sequence boundaries as one sequence would "
                "silently lose Gemma-4's sliding-window and padding-mask semantics."
            )

        raise NotImplementedError(
            "Gemma4CoreAttention currently supports packed THD attention only. "
            "The SBHD path needs an explicit causal sliding-window mask before it can be enabled safely."
        )
