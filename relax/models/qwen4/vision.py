# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4 visual projection using the registered batch-invariant GEMM."""

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import Qwen3VLVisionPatchEmbed
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel
from megatron.core.packed_seq_params import PackedSeqParams
from torch import Tensor
from torch.nn import functional as F


class Qwen4SharedVisionAttention(Qwen3VLSelfAttention):
    @staticmethod
    def _apply_rotary_pos_emb_absolute(t, freqs, *, config, cu_seqlens=None):
        from sglang.srt.layers.rotary_embedding import apply_rotary_pos_emb

        if config.rotary_interleaved or config.apply_rope_fusion or config.context_parallel_size != 1:
            raise NotImplementedError("Shared Qwen4 vision RoPE requires noninterleaved, unfused CP1")
        shape = t.shape
        rows = t.reshape(t.shape[0], -1, t.shape[-1])
        phase = freqs.reshape(t.shape[0], t.shape[-1]).float()
        output, _ = apply_rotary_pos_emb(rows, rows, phase.cos(), phase.sin())
        return output.reshape(shape)


class Qwen4SharedVisionPatchEmbed(Qwen3VLVisionPatchEmbed):
    def forward(self, hidden_states: Tensor) -> Tensor:
        weight = self.proj.weight.reshape(self.embed_dim, -1)
        pixels = hidden_states.to(weight.dtype).reshape(-1, weight.shape[1])
        return F.linear(pixels, weight, self.proj.bias)


class Qwen4SharedVisionModel(Qwen3VLVisionModel):
    def __init__(self, transformer_config, *args, **kwargs) -> None:
        super().__init__(transformer_config, *args, **kwargs)
        # Preserve native parameter names; replacement happens before HF loading.
        self.patch_embed = Qwen4SharedVisionPatchEmbed(transformer_config)
        self.merger.activation_func = F.gelu

        # Fix the order of FlashAttention's blockwise dQ reductions only in the shared vision tower.
        for layer in self.decoder.layers:
            flash = getattr(layer.self_attention.core_attention, "flash_attention", None)
            if flash is not None:
                flash.deterministic = True

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    def fast_pos_embed_interpolate(self, grid_thw: Tensor) -> Tensor:
        from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel

        if grid_thw.is_cuda:
            raise ValueError("Shared Qwen4 vision requires the native host grid_thws metadata path")
        return Qwen3VLMoeVisionModel.fast_pos_embed_interpolate_from_list(self, grid_thw.tolist())

    def build_packed_seq_params(self, grid_thw: Tensor) -> PackedSeqParams:
        params = super().build_packed_seq_params(grid_thw)
        # Geometry stays on CPU; attention offsets use one bounded H2D copy.
        cu_seqlens = params.cu_seqlens_q.to(device=self.device)
        params.cu_seqlens_q = cu_seqlens
        params.cu_seqlens_kv = cu_seqlens
        params.max_seqlen_q = int(params.max_seqlen_q)
        params.max_seqlen_kv = int(params.max_seqlen_kv)
        return params


def bind_vision(spec):
    """Select the shared Qwen3-VL vision program without changing parameter
    names."""
    from copy import copy

    from megatron.core.transformer.torch_norm import WrappedTorchNorm

    spec = copy(spec)
    spec.module = Qwen4SharedVisionModel
    spec.params = dict(spec.params)
    layer = copy(spec.params["transformer_layer_spec"])
    layer.submodules = copy(layer.submodules)
    attention = copy(layer.submodules.self_attention)
    attention.module = Qwen4SharedVisionAttention
    layer.submodules.self_attention = attention
    spec.params["transformer_layer_spec"] = layer
    merger = copy(spec.params["patch_merger_spec"])
    merger.patch_norm = WrappedTorchNorm
    spec.params["patch_merger_spec"] = merger
    return spec
