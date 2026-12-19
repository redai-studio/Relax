# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native Qwen4 GDN parameters with serving forward and same-math backward.

Whole packed documents start from zero state. CP2 redistributes sequence shards
to disjoint head shards through native GDN all-to-all. Forward keeps serving's
BF16 beta rounding and fixed chunk-64 program. Backward recomputes FLA's saved
intermediates from the actual forward inputs; it is not claimed bitwise equal
to native training gradients.
"""

from itertools import accumulate

import torch
from megatron.core.ssm.gated_delta_net.common import a2a_cp_to_hp, a2a_hp_to_cp, get_parameter_local_cp
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from torch import Tensor

from relax.utils.env import Envs


def _core_forward(
    mixed: Tensor, a: Tensor, b: Tensor, a_log: Tensor, dt_bias: Tensor, cu: Tensor, heads: tuple[int, int, int, int]
) -> Tensor:
    from sglang.kernels.ops.attention.fla.gdn_chunked.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating

    hk, dk, hv, dv = heads
    rows = mixed.shape[0]
    q, k, v = mixed.split((hk * dk, hk * dk, hv * dv), dim=-1)
    g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
    state = mixed.new_zeros((cu.numel() - 1, hv, dv, dk), dtype=torch.float32)
    slots = torch.arange(cu.numel() - 1, device=mixed.device, dtype=torch.int64)
    return chunk_gated_delta_rule(
        q.reshape(1, rows, hk, dk).contiguous(),
        k.reshape(1, rows, hk, dk).contiguous(),
        v.reshape(1, rows, hv, dv).contiguous(),
        g,
        beta,
        initial_state=state,
        initial_state_indices=slots,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        fixed_output_tile=True,
    )[0]


def _core_reference(
    mixed: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu: Tensor,
    lengths: tuple[int, ...],
    heads: tuple[int, int, int, int],
) -> Tensor:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    hk, dk, hv, dv = heads
    rows = mixed.shape[0]
    q, k, v = mixed.split((hk * dk, hk * dk, hv * dv), dim=-1)
    repeat = hv // hk
    q = q.reshape(1, rows, hk, dk).repeat_interleave(repeat, dim=2)
    k = k.reshape(1, rows, hk, dk).repeat_interleave(repeat, dim=2)
    v = v.reshape(1, rows, hv, dv)
    g = -a_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid().to(v.dtype)
    return chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g[None],
        beta=beta[None],
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu.long(),
        cu_seqlens_cpu=torch.tensor([0, *accumulate(lengths)], dtype=torch.int64),
    )[0]


class _ServingGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed, a, b, a_log, dt_bias, cu, lengths, heads):
        ctx.save_for_backward(mixed, a, b, a_log, dt_bias, cu)
        ctx.lengths, ctx.heads = lengths, heads
        return _core_forward(mixed, a, b, a_log, dt_bias, cu, heads)

    @staticmethod
    def backward(ctx, grad):
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode

        *inputs, cu = ctx.saved_tensors
        leaves = [x.detach().requires_grad_(x.requires_grad) for x in inputs]
        with torch.enable_grad(), set_batch_invariant_mode(False):
            out = _core_reference(*leaves, cu, ctx.lengths, ctx.heads)
            wanted = [x for x in leaves if x.requires_grad]
            gradients = iter(torch.autograd.grad(out, wanted, grad))
        return *(next(gradients) if x.requires_grad else None for x in leaves), None, None, None


def serving_gdn(
    mixed: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu: Tensor,
    lengths: tuple[int, ...],
    heads: tuple[int, int, int, int],
) -> Tensor:
    """Packed post-convolution QKV and raw gates -> [1, rows, value_heads,
    dim]."""
    hk, dk, hv, dv = heads
    if (dk, dv) != (128, 128) or hv % hk:
        raise NotImplementedError("Qwen4 GDN requires the qualified grouped K=V=128 geometry")
    if not lengths or min(lengths) <= 0 or sum(lengths) != mixed.shape[0] or cu.numel() != len(lengths) + 1:
        raise ValueError("Qwen4 GDN needs whole, nonempty packed documents covering the rows")
    if mixed.shape[1:] != (2 * hk * dk + hv * dv,) or a.shape != (mixed.shape[0], hv) or b.shape != a.shape:
        raise ValueError("Qwen4 GDN projection and gate geometry do not match")
    if mixed.dtype != torch.bfloat16 or a.dtype != mixed.dtype or b.dtype != mixed.dtype:
        raise ValueError("Qwen4 shared GDN currently qualifies BF16 activations only")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (mixed, a, b, a_log, dt_bias)):
        return _ServingGDN.apply(mixed, a, b, a_log, dt_bias, cu, lengths, heads)
    return _core_forward(mixed, a, b, a_log, dt_bias, cu, heads)


class _ServingConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cu, lengths):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        ctx.save_for_backward(x, weight, cu)
        ctx.lengths = lengths
        state = x.new_zeros((len(lengths), x.shape[1], 4))
        return causal_conv1d_fn(
            x.t(),
            weight,
            None,
            conv_states=state,
            has_initial_state=torch.zeros(len(lengths), device=x.device, dtype=torch.bool),
            query_start_loc=cu,
            seq_lens_cpu=list(lengths),
            activation="silu",
        ).t()

    @staticmethod
    def backward(ctx, grad):
        from fla.modules.convolution import causal_conv1d
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode

        x, weight, cu = ctx.saved_tensors
        leaves = [t.detach().requires_grad_(t.requires_grad) for t in (x, weight)]
        with torch.enable_grad(), set_batch_invariant_mode(False):
            out, _ = causal_conv1d(
                leaves[0][None],
                leaves[1],
                activation="silu",
                cu_seqlens=cu.long(),
                cu_seqlens_cpu=torch.tensor([0, *accumulate(ctx.lengths)], dtype=torch.int64),
            )
            gradients = iter(torch.autograd.grad(out[0], [t for t in leaves if t.requires_grad], grad))
        return *(next(gradients) if t.requires_grad else None for t in leaves), None, None


def serving_conv(x: Tensor, weight: Tensor, cu: Tensor, lengths: tuple[int, ...]) -> Tensor:
    """Serving's packed width-4 SiLU convolution; FLA supplies its backward."""
    if x.ndim != 2 or weight.shape != (x.shape[1], 4) or x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("Qwen4 convolution requires BF16 [rows, channels] and [channels, 4]")
    return _ServingConv.apply(x, weight, cu, lengths)


class _ServingGatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, activation):
        from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated

        if Envs.RELAX_GDN_NORM_BF16_ROUND:
            raise NotImplementedError("Qwen4 shared GDN does not qualify RELAX_GDN_NORM_BF16_ROUND=1")
        ctx.save_for_backward(x, gate, weight)
        ctx.eps = eps
        ctx.activation = activation
        # Use the actual serving wrapper; it preserves x for our backward.
        return rms_norm_gated(
            x=x,
            weight=weight,
            bias=None,
            z=gate,
            eps=eps,
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation=activation,
        )

    @staticmethod
    def backward(ctx, grad):
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode

        x, gate, weight = ctx.saved_tensors
        dx = torch.empty_like(x) if x.requires_grad else None
        dg = torch.empty_like(gate) if gate.requires_grad else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if weight.requires_grad else None
        # The public GDN norm backward's bounded FP32 reference, with no new kernel.
        for lo in range(0, x.shape[0], 1 << 18):
            hi = min(lo + (1 << 18), x.shape[0])
            leaves = [t.detach().float().requires_grad_(t.requires_grad) for t in (x[lo:hi], gate[lo:hi], weight)]
            with torch.enable_grad(), set_batch_invariant_mode(False):
                xf, gf, wf = leaves
                ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
                activated_gate = gf.sigmoid() if ctx.activation == "sigmoid" else torch.nn.functional.silu(gf)
                ref = ref * wf * activated_gate
                gradients = iter(
                    torch.autograd.grad(
                        ref,
                        [t for t in leaves if t.requires_grad],
                        grad[lo:hi].float(),
                    )
                )
            if dx is not None:
                dx[lo:hi] = next(gradients)
            if dg is not None:
                dg[lo:hi] = next(gradients)
            if dw is not None:
                dw += next(gradients)
        return dx, dg, None if dw is None else dw.to(weight.dtype), None, None


def serving_gated_norm(x: Tensor, gate: Tensor, weight: Tensor, eps: float, activation: str = "sigmoid") -> Tensor:
    """Serving's gated RMSNorm: Qwen4 uses sigmoid, Qwen3.5 uses swish/SiLU."""
    if activation not in ("sigmoid", "swish"):
        raise ValueError(f"Unsupported shared GDN output gate: {activation}")
    shape = x.shape
    return _ServingGatedNorm.apply(
        x.reshape(-1, shape[-1]).contiguous(),
        gate.reshape(-1, shape[-1]).contiguous(),
        weight,
        eps,
        activation,
    ).reshape(shape)


class Qwen4SharedGDN(GatedDeltaNet):
    """Keep native parameter, checkpoint, process-group and recompute
    ownership."""

    def _forward_compute(
        self,
        hidden_states,
        batch,
        seq_len_post_headwise,
        cp_size_headwise,
        cp_group_headwise,
        cp_size_chunkwise,
        cp_group_chunkwise,
        cu_seqlens_q,
        packed_seq_params,
        chunkwise_cp_context,
    ):
        if self.tp_size != 1 or cp_size_headwise not in (1, 2) or cp_size_chunkwise != 1 or self.sp_size != 1:
            raise NotImplementedError("Qwen4 shared GDN requires TP1 and headwise CP1-or-2 without SP")
        if batch != 1 or packed_seq_params is None or packed_seq_params.qkv_format != "thd":
            raise ValueError("Qwen4 shared GDN requires whole documents in packed THD")
        if self.bias or self.conv_bias or not self.use_qk_l2norm or self.conv_kernel_dim != 4:
            raise NotImplementedError("Qwen4 shared GDN requires bias-free width-4 convolution and QK L2 norm")
        if self.recompute_norm_out:
            raise NotImplementedError("Use native whole-GDN recompute; norm-only recompute is not qualified")
        offsets = getattr(packed_seq_params, "qsa_select_offsets_cpu", None)
        if offsets is None:
            offsets = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
        if offsets is None:
            raise ValueError("Qwen4 shared GDN needs producer-owned host document boundaries")
        lengths = tuple(end - start for start, end in zip(offsets, offsets[1:]))
        if not lengths or offsets[0] != 0 or offsets[-1] != seq_len_post_headwise:
            raise ValueError("Qwen4 GDN physical document boundaries must cover the packed rows")
        if cp_size_headwise > 1 and any(length % (2 * cp_size_headwise) for length in lengths):
            raise ValueError("Qwen4 GDN CP requires each physical document to divide into zigzag chunks")
        projected, bias = self.in_proj(hidden_states)
        if bias is not None:
            raise NotImplementedError("Qwen4 shared GDN does not qualify a projection bias")
        projected, inverse = a2a_cp_to_hp(
            projected,
            self.in_proj_split_sections,
            cp_size_headwise,
            cp_group_headwise,
            cu_seqlens_q,
            seq_len_post_headwise,
            packed_seq_params,
        )
        qkv, z, beta, alpha = projected[:, 0].split(self._get_feat_dim_split(cp_size_headwise), dim=-1)
        # Saved narrow gate views would retain the entire projected buffer.
        # Each consumer owns only its slice; preserve values and autograd.
        z, beta, alpha = z.contiguous(), beta.contiguous(), alpha.contiguous()
        del projected
        conv_weight = get_parameter_local_cp(
            self.conv1d.weight,
            dim=0,
            cp_group=cp_group_headwise,
            split_sections=[self.qk_dim_local_tp, self.qk_dim_local_tp, self.v_dim_local_tp],
        )
        a_log = get_parameter_local_cp(self.A_log, dim=0, cp_group=cp_group_headwise)
        dt_bias = get_parameter_local_cp(self.dt_bias, dim=0, cp_group=cp_group_headwise)
        qkv = serving_conv(qkv.contiguous(), conv_weight[:, 0], cu_seqlens_q, lengths)
        core = serving_gdn(
            qkv,
            alpha,
            beta,
            a_log,
            dt_bias,
            cu_seqlens_q,
            lengths,
            (
                self.num_key_heads // cp_size_headwise,
                self.key_head_dim,
                self.num_value_heads // cp_size_headwise,
                self.value_head_dim,
            ),
        )
        # Bridge stores an offset for this ordinary HF RMS gain. Match the
        # BF16 value that native HF export passes to serving.
        gain = self.out_norm.weight.float()
        if self.config.layernorm_zero_centered_gamma:
            gain = gain + 1
        gain = gain.to(core.dtype)
        normed = serving_gated_norm(
            core,
            z.reshape_as(core),
            gain,
            self.config.layernorm_epsilon,
            activation=(
                "swish"
                if (self.config.linear_attention_output_gate_activation or self.activation) in ("silu", "swish")
                else self.config.linear_attention_output_gate_activation
            ),
        )
        normed = a2a_hp_to_cp(
            normed.reshape(seq_len_post_headwise, 1, self.v_dim // cp_size_headwise),
            cp_size_headwise,
            cp_group_headwise,
            packed_seq_params,
            inverse,
        )
        return self.out_proj(normed)


def bind_gdn(spec) -> None:
    """Select the shared program without mutating the native factory's
    specs."""
    from copy import copy

    for layer in spec.layer_specs:
        attention = layer.submodules.self_attention
        if attention.module is GatedDeltaNet:
            attention = copy(attention)
            attention.module = Qwen4SharedGDN
            layer.submodules.self_attention = attention
