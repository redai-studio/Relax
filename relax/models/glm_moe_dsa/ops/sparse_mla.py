# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Autograd wrapper for the fused tilelang sparse MLA fwd/bwd kernels."""

import torch


class SparseMLA(torch.autograd.Function):
    """Sparse Multi-Latent Attention autograd function backed by tilelang
    kernels."""

    @staticmethod
    def forward(ctx, q, kv, indices, scaling):
        """Run the fused sparse MLA forward pass.

        Args:
            ctx: Autograd context used to save the tensors and the scaling factor required for the backward pass
            q: Query tensor (seq_len, heads, dim_plus_tail_dim)
            kv: Key-Value tensor (seq_len_kv, kv_group, dim_plus_tail_dim)
            indices: Sparse indices tensor (seq_len, kv_group, topk)
            scaling: Scaling factor applied to attention scores before softmax

        Returns:
            out: Output tensor (seq_len, heads, dim)
        """
        from .tilelang_sparse_mla_fwd import sparse_mla_fwd_interface

        indices = indices.contiguous()
        q, kv = q.contiguous(), kv.contiguous()
        ctx.scaling = scaling

        tl_out, tl_lse = sparse_mla_fwd_interface(q, kv, indices, sm_scale=scaling)

        # Save tensors for backward pass
        ctx.save_for_backward(q, kv, indices, tl_out, tl_lse)

        return tl_out, tl_lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):
        """Compute gradients for the fused sparse MLA backward pass.

        Args:
            ctx: Autograd context used to retrieve the tensors and the scaling factor required for the backward pass
            grad_output: Gradient of the loss with respect to output
            grad_lse: Gradient of the loss with respect to the LSE output, unused in this implementation

        Returns:
            Gradients for q, kv, and indices (None for indices)
        """
        from .tilelang_sparse_mla_bwd import sparse_mla_bwd

        q, kv, indices, tl_out, tl_lse = ctx.saved_tensors
        scaling = ctx.scaling

        tl_dq, tl_dkv = sparse_mla_bwd(q, kv, tl_out, grad_output.contiguous(), indices, tl_lse, sm_scale=scaling)

        # Return gradients for each input (None for indices as it's not differentiable)
        return tl_dq, tl_dkv, None, None
