# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.8-Next Gated Residual binding: rollout forward, Miles FP32-chain
backward.

The forward delegates to SGLang's pinned TOP program, so trainer scores see the
rollout bytes. The backward differentiates the FP32 chain at the same inputs;
it ignores the forward's BF16 rounding boundaries and is not bitwise qualified.
"""

import torch
from megatron.core.transformer.hyper_connection import (
    GatedResidualHyperConnection,
    GatedResidualOutputMixer,
)


class _TopHCMixInject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d, weight, w_down, w_up, w_inject, n, eps):
        from sglang.kernels.ops.gemm.hc_mix_invariant import hc_inject, hc_mix

        mixed, normed, rstd = hc_mix(x2d, norm_weight=weight, w_down=w_down, w_up=w_up, n=n, eps=eps)
        if w_inject is not None:
            h_post = hc_inject(normed, w_inject=w_inject, n=n)
        else:
            h_post = x2d.new_empty(0, dtype=torch.float32)
        ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd)
        ctx.n, ctx.eps = n, eps
        return mixed, h_post

    @staticmethod
    def backward(ctx, dmixed, dh_post):
        from megatron.core.fusions.hyper_connection_backward import mix_inject_backward

        x2d, weight, w_down, w_up, w_inject, rstd = ctx.saved_tensors
        return mix_inject_backward(
            x2d=x2d,
            weight=weight,
            w_down=w_down,
            w_up=w_up,
            w_inject=w_inject,
            rstd=rstd,
            n=ctx.n,
            eps=ctx.eps,
            dmixed=dmixed,
            dh_post=dh_post,
        )


class _TopHCCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual2d, y2d, h_post, n):
        from sglang.kernels.ops.gemm.hc_mix_invariant import hc_combine

        out = hc_combine(residual2d, y2d=y2d, h_post=h_post, n=n)
        ctx.save_for_backward(y2d, h_post)
        ctx.n = n
        return out

    @staticmethod
    def backward(ctx, dout):
        from megatron.core.fusions.hyper_connection_backward import combine_backward

        y2d, h_post = ctx.saved_tensors
        dy, dh_post = combine_backward(y2d=y2d.contiguous(), h_post=h_post, n=ctx.n, dout=dout)
        return dout, dy, dh_post, None


def top_hc_mix_inject(x, weight, w_down, w_up, w_inject, n: int, eps: float):
    """Same signature and shapes as
    ``miles.kernels.hyper_connection.hc.hc_mix_inject``."""
    lead = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    mixed, h_post = _TopHCMixInject.apply(x2d, weight, w_down, w_up, w_inject, n, eps)
    mixed = mixed.reshape(*lead, -1)
    if w_inject is not None:
        h_post = h_post.reshape(*lead, n)
    return mixed, h_post


def top_hc_combine(residual, block_output, h_post, n: int):
    """Same signature and shapes as
    ``miles.kernels.hyper_connection.hc.hc_combine``."""
    lead = residual.shape[:-1]
    r2d = residual.reshape(-1, residual.shape[-1]).contiguous()
    y2d = block_output.reshape(-1, block_output.shape[-1]).contiguous()
    hp2d = h_post.reshape(-1, n).float()
    out = _TopHCCombine.apply(r2d, y2d, hp2d, n)
    return out.reshape(*lead, -1)


def _read(module, hidden_states):
    inject = module.block_inject_weight
    return top_hc_mix_inject(
        hidden_states,
        module.hc_norm.weight,
        module.input_mix_weight_down.weight,
        module.input_mix_weight_up.weight,
        None if inject is None else inject.weight,
        module.n,
        module.norm_eps,
    )


class Qwen4SharedHC(GatedResidualHyperConnection):
    def _mix(self, hidden_states):
        return _read(self, hidden_states)

    @staticmethod
    def _inject(residual, inject, x, bias, n):
        if bias is not None:
            raise NotImplementedError("Qwen4 shared HC does not qualify biased sublayers")
        return top_hc_combine(residual, x, inject, n)

    def fused_h_res_h_post_bda(
        self,
        h_res,
        original_residual,
        h_post,
        layer_output_with_bias,
        dropout_prob,
        training,
        fused,
        manager=None,
    ):
        if dropout_prob != 0 and training:
            raise NotImplementedError("Qwen4 shared HC requires zero dropout")
        return super().fused_h_res_h_post_bda(
            h_res,
            original_residual,
            h_post,
            layer_output_with_bias,
            dropout_prob,
            training,
            fused,
            manager,
        )


class Qwen4SharedHCOutputMixer(GatedResidualOutputMixer):
    def _mix(self, hidden_states):
        return _read(self, hidden_states)


def bind_hyper_connections(spec):
    for layer in spec.layer_specs:
        for role in ("self_attention_hyper_connection", "mlp_hyper_connection"):
            previous = getattr(layer.submodules, role)
            if previous not in (GatedResidualHyperConnection, Qwen4SharedHC):
                raise TypeError(f"Unexpected Qwen4 HC specification: {previous}")
            setattr(layer.submodules, role, Qwen4SharedHC)
    if spec.layer_norm not in (GatedResidualOutputMixer, Qwen4SharedHCOutputMixer):
        raise TypeError(f"Unexpected Qwen4 output mixer: {spec.layer_norm}")
    spec.layer_norm = Qwen4SharedHCOutputMixer
