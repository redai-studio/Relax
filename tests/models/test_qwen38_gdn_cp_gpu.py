# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bitwise parity tests for the GDN CP fused Triton reorder and split
kernels."""

import pytest
import torch
from megatron.core.ssm.gated_delta_net import common

from relax.models.qwen3_8 import gdn_cp
from relax.models.qwen3_8.ops import gdn_cp_ops


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GDN CP Triton kernels")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sections,cp_size", [((512, 256, 128, 16, 16), 4), ((300, 140, 20, 12), 4)])
def test_pack_unpack_runs_a2a_triton_bitwise_parity(dtype, sections, cp_size):
    device = torch.device("cuda")
    torch.manual_seed(11)
    perm, inv, a2a_runs = gdn_cp._head_permutations(sections, cp_size, device)
    s_in = 37
    c_full = sum(sections)
    c_hp = c_full // cp_size
    x = torch.randn(s_in, 1, c_full, dtype=dtype, device=device)

    expected_send = torch.cat(torch.split(x.index_select(-1, perm).reshape(-1, c_full), c_hp, dim=1), dim=0)
    actual_send = gdn_cp_ops.pack_runs_to_a2a_triton(x, a2a_runs, cp_size)
    torch.testing.assert_close(actual_send, expected_send, atol=0, rtol=0)

    grad_a2a = torch.randn_like(actual_send)
    expected_dx = torch.cat(torch.split(grad_a2a, s_in, dim=0), dim=-1).reshape(x.shape).index_select(-1, inv)
    actual_dx = gdn_cp_ops.unpack_a2a_to_runs_triton(grad_a2a, a2a_runs, cp_size, tuple(x.shape))
    torch.testing.assert_close(actual_dx, expected_dx, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("c_hp,cp_size", [(256, 8), (130, 4)])
def test_cp_blocks_transpose_triton_bitwise_parity(dtype, c_hp, cp_size):
    device = torch.device("cuda")
    torch.manual_seed(13)
    s_out = 29
    blocks = torch.randn(cp_size * s_out, c_hp, dtype=dtype, device=device)

    expected_flat = torch.cat(torch.split(blocks, s_out, dim=0), dim=-1).reshape(s_out, 1, cp_size * c_hp)
    actual_flat = gdn_cp_ops.cp_blocks_to_last_dim_triton(blocks, cp_size, (s_out, 1, cp_size * c_hp))
    torch.testing.assert_close(actual_flat, expected_flat, atol=0, rtol=0)

    grad_flat = torch.randn_like(actual_flat)
    expected_blocks = torch.cat(torch.split(grad_flat.reshape(-1, cp_size * c_hp), c_hp, dim=1), dim=0)
    actual_blocks = gdn_cp_ops.last_dim_to_cp_blocks_triton(grad_flat, cp_size)
    torch.testing.assert_close(actual_blocks, expected_blocks, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("c_dim", [512, 300])
def test_permute_dim0_triton_bitwise_parity(dtype, c_dim):
    device = torch.device("cuda")
    torch.manual_seed(17)
    num_rows = 64
    x = torch.randn(num_rows, 1, c_dim, dtype=dtype, device=device)
    idx = torch.randperm(num_rows, device=device)
    actual = gdn_cp_ops.permute_dim0_triton(x, idx)
    expected = x.index_select(0, idx)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sections", [(512, 512, 2, 2), (300, 140, 5, 7)])
@pytest.mark.parametrize("drop_grad_idx", [None, 1])
def test_fused_gather_rows_and_split4_cuda_bitwise_parity(dtype, sections, drop_grad_idx):
    device = torch.device("cuda")
    torch.manual_seed(23)
    num_rows = 48
    idx = torch.randperm(num_rows, device=device)
    inv = torch.argsort(idx)
    x_ref = torch.randn(num_rows, 1, sum(sections), dtype=dtype, device=device, requires_grad=True)
    x_act = x_ref.detach().clone().requires_grad_(True)

    ref_outs = torch.split(x_ref.index_select(0, idx).transpose(0, 1), sections, dim=-1)
    act_outs = gdn_cp_ops.FusedGatherRowsAndSplit4.apply(x_act, idx, inv, sections)
    for got, want in zip(act_outs, ref_outs, strict=True):
        assert got.is_contiguous()
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    grads = [torch.randn_like(t) for t in ref_outs]
    ref_active = [(t, g) for i, (t, g) in enumerate(zip(ref_outs, grads, strict=True)) if i != drop_grad_idx]
    act_active = [(t, g) for i, (t, g) in enumerate(zip(act_outs, grads, strict=True)) if i != drop_grad_idx]
    (ref_dx,) = torch.autograd.grad([t for t, _ in ref_active], x_ref, [g for _, g in ref_active])
    (act_dx,) = torch.autograd.grad([t for t, _ in act_active], x_act, [g for _, g in act_active])
    torch.testing.assert_close(act_dx, ref_dx, atol=0, rtol=0)


def test_gdn_cp_triton_kernels_handle_empty_inputs():
    device = torch.device("cuda")
    _, _, a2a_runs = gdn_cp._head_permutations((16, 8, 8), 2, device)
    empty_x = torch.empty((0, 1, 32), dtype=torch.bfloat16, device=device)
    assert gdn_cp_ops.pack_runs_to_a2a_triton(empty_x, a2a_runs, 2).shape == (0, 16)
    empty_g = torch.empty((0, 16), dtype=torch.bfloat16, device=device)
    assert gdn_cp_ops.unpack_a2a_to_runs_triton(empty_g, a2a_runs, 2, (0, 1, 32)).shape == (0, 1, 32)
    assert gdn_cp_ops.cp_blocks_to_last_dim_triton(empty_g, 2, (0, 1, 32)).shape == (0, 1, 32)
    assert gdn_cp_ops.last_dim_to_cp_blocks_triton(empty_x, 2).shape == (0, 16)
    empty_idx = torch.empty((0,), dtype=torch.int64, device=device)
    assert gdn_cp_ops.permute_dim0_triton(empty_x, empty_idx).shape == (0, 1, 32)
    y0, y1, y2, y3 = gdn_cp_ops.gather_rows_split4_triton(empty_x, empty_idx, (16, 8, 4, 4))
    assert (y0.shape, y1.shape, y2.shape, y3.shape) == ((1, 0, 16), (1, 0, 8), (1, 0, 4), (1, 0, 4))
    assert gdn_cp_ops.gather_split4_to_rows_triton(y0, y1, y2, y3, empty_idx, (16, 8, 4, 4)).shape == (0, 1, 32)
    assert common._build_head_perm_for_split_sections((16, 8, 8), 2, device).numel() == 32


def test_grouped_qkv_l2_matches_fla() -> None:
    from fla.modules.l2norm import l2norm

    torch.manual_seed(42)
    x = torch.randn(1, 122, 8192, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    qk, v = x.view(1, 122, 64, 128).chunk(2, dim=2)
    q, k = l2norm(qk.contiguous()).chunk(2, dim=2)
    expected = (q, k, v)
    actual = gdn_cp_ops.FusedSplitQKVL2.apply(x)
    # FLA may autotune to a different FP32 reduction order before the BF16 cast.
    torch.testing.assert_close(actual[:2], expected[:2], rtol=1e-2, atol=1e-5)
    torch.testing.assert_close(actual[2], v, rtol=0, atol=0)

    grads = tuple(torch.randn_like(t) for t in expected)
    (dx,) = torch.autograd.grad(actual, x, grads)
    (ref_dx,) = torch.autograd.grad(expected, x, grads)
    torch.testing.assert_close(dx[..., :4096], ref_dx[..., :4096], rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(dx[..., 4096:], ref_dx[..., 4096:], rtol=0, atol=0)
