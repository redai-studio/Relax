# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Verify TE 2.18.0 context-parallel backward zeros THD padding tails without host sync."""

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")


def _build_cp_backward_ctx(
    cp,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q_padded: torch.Tensor,
    cu_seqlens_kv_padded: torch.Tensor,
) -> SimpleNamespace:
    kv = torch.cat([k.reshape(-1), v.reshape(-1)])
    softmax_lse = torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
    tensors_to_save, tensor_objects = cp.prepare_for_saving(
        None,
        None,
        None,
        q,
        kv,
        out,
        softmax_lse,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
        None,
        None,
    )
    return SimpleNamespace(
        saved_tensors=tuple(tensors_to_save),
        tensor_objects=tensor_objects,
        cp_group_a2a=None,
        cp_size_a2a=1,
        rank_a2a=0,
        cp_group=None,
        cp_global_ranks=[0],
        cp_stream=None,
        dropout_p=0.0,
        max_seqlen_q=q.shape[0],
        max_seqlen_kv=k.shape[0],
        softmax_scale=1.0,
        attn_mask_type="padding",
        attn_bias_type="no_bias",
        attn_bias_shape=None,
        deterministic=False,
        use_fused_attention=False,
        pad_between_seqs=True,
        softmax_lse_in_packed_format=True,
        second_half_lse_seqlen=None,
        fp8=False,
        fp8_meta=None,
        is_input_fp8=False,
        is_output_fp8=False,
        use_flash_attn_3=False,
        orig_q_shape=q.shape,
        orig_k_shape=k.shape,
        orig_v_shape=v.shape,
        orig_o_shape=out.shape,
        post_a2a_o_shape=out.shape,
        k_numel=k.numel(),
        k_shape=k.shape,
        v_shape=v.shape,
        o_shape=out.shape,
        qkv_format="thd",
        qkv_layout="thd_thd_thd",
        fwd_nominal_dtype=q.dtype,
        dQKV_quantizer=None,
        dO_quantizer=None,
        dP_quantizer=None,
        QKV_quantizer=None,
        O_quantizer=None,
        S_quantizer=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU with TE 2.18.0")
@pytest.mark.parametrize("q_end,kv_end", [(0, 0), (7, 9), (3, 5), (7, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_te_cp_padding_zeros_tail_without_host_scalar_reads(monkeypatch, q_end, kv_end, dtype):
    from transformer_engine.pytorch.attention.dot_product_attention import context_parallel as cp

    device = "cuda"
    q = torch.randn(7, 2, 3, device=device, dtype=dtype)
    k = torch.randn(9, 2, 3, device=device, dtype=dtype)
    v = torch.randn(9, 2, 3, device=device, dtype=dtype)
    out = torch.randn(7, 2, 3, device=device, dtype=dtype)
    dout = torch.randn(7, 2, 3, device=device, dtype=dtype)

    gradients = [torch.randn(2, n, 3, device=device, dtype=dtype).transpose(0, 1) for n in (7, 9, 9)]
    for grad, end in zip(gradients, (q_end, kv_end, kv_end)):
        grad[end:] = float("nan")
        grad[end::2] = float("inf")
    expected = [grad.clone() for grad in gradients]
    for grad, end in zip(expected, (q_end, kv_end, kv_end)):
        grad[end:] = 0

    cu_seqlens_q_padded = torch.tensor([0, q_end], dtype=torch.int32, device=device)
    cu_seqlens_kv_padded = torch.tensor([0, kv_end], dtype=torch.int32, device=device)
    ctx = _build_cp_backward_ctx(cp, q, k, v, out, cu_seqlens_q_padded, cu_seqlens_kv_padded)

    def reject_scalar_read(*args, **kwargs):
        raise AssertionError("Padding must not convert a tensor boundary to a host scalar")

    after_nvtx_pop = False
    pre_final_zero_fill_snapshots: list[torch.Tensor] = []
    orig_nvtx_range_pop = cp.nvtx_range_pop
    orig_setitem = torch.Tensor.__setitem__

    def record_nvtx_pop(*args, **kwargs):
        nonlocal after_nvtx_pop
        after_nvtx_pop = True
        return orig_nvtx_range_pop(*args, **kwargs)

    def snapshot_before_final_zero_fill(self, key, value):
        if after_nvtx_pop:
            pre_final_zero_fill_snapshots.append(self.clone())
        return orig_setitem(self, key, value)

    with monkeypatch.context() as patch:
        # Isolate multi-rank P2P collectives and the external FlashAttention kernel
        # so AttnFuncWithCPAndKVP2P.backward executes its real THD padding path on 1 GPU.
        patch.setattr(cp, "get_distributed_world_size", lambda _group: 1)
        patch.setattr(cp, "get_distributed_rank", lambda _group: 0)
        patch.setattr(cp, "flash_attn_p2p_communicate", lambda *args, **kwargs: [])
        patch.setattr(cp, "cp_p2p_bwd_flash_attn", lambda *args, **kwargs: tuple(gradients))
        patch.setattr(cp, "nvtx_range_pop", record_nvtx_pop)
        patch.setattr(torch.Tensor, "__setitem__", snapshot_before_final_zero_fill)
        patch.setattr(torch.Tensor, "__index__", reject_scalar_read)
        patch.setattr(torch.Tensor, "item", reject_scalar_read)
        result = cp.AttnFuncWithCPAndKVP2P.backward(ctx, dout)

    assert len(pre_final_zero_fill_snapshots) == 3
    for snap, reference in zip(pre_final_zero_fill_snapshots, expected):
        torch.testing.assert_close(snap, reference, rtol=0, atol=0)

    dq, dk, dv = result[1], result[2], result[3]
    for grad, reference in zip((dq, dk, dv), expected):
        torch.testing.assert_close(grad, reference, rtol=0, atol=0)
