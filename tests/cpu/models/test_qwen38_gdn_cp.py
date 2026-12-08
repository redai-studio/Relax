# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise GDN reorders and gradients over two Gloo ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net import common, gdn
from torch.utils._python_dispatch import TorchDispatchMode

from relax.models.qwen3_8 import gdn_cp


class _RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.add(func)
        return func(*args, **(kwargs or {}))


def _compare(rank: int, store: str) -> None:
    from megatron.core.ssm.gated_delta_net import kda

    dist.init_process_group("gloo", init_method=store, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(1729 + rank)
        group = dist.group.WORLD
        sections = (8, 4, 2)
        cu = torch.tensor([0, 8, 24], dtype=torch.int32)
        thd = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        gdn_cp.install()
        gdn_cp.install()
        assert kda.a2a_cp_to_hp is common.a2a_cp_to_hp and kda.a2a_hp_to_cp is common.a2a_hp_to_cp
        for dtype in (torch.float32, torch.bfloat16):
            for packed in (thd, None):
                x = torch.randn(12, 1, sum(sections), dtype=dtype, requires_grad=True)
                expected, inv = common.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed)
                actual, actual_inv = gdn.a2a_cp_to_hp(x, sections, 2, group, cu, 24, packed)
                torch.testing.assert_close(actual_inv, inv, atol=0, rtol=0)
                # Independent HP input keeps a matching pair of wrong permutations
                # from cancelling in a round trip.
                y = torch.randn_like(expected, requires_grad=True)
                for result, reference, source in (
                    (actual, expected, x),
                    (
                        gdn.a2a_hp_to_cp(y, 2, group, packed, actual_inv),
                        common.a2a_hp_to_cp(y, 2, group, packed, inv),
                        y,
                    ),
                ):
                    torch.testing.assert_close(result, reference, atol=0, rtol=0)
                    grad = torch.randn_like(result)
                    (expected_grad,) = torch.autograd.grad(reference, source, grad)
                    with _RecordOps() as backward:
                        (actual_grad,) = torch.autograd.grad(result, source, grad)
                    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
                    # A permutation has a unique source for each gradient and needs no accumulation.
                    assert backward.ops.isdisjoint(
                        {
                            torch.ops.aten.index_add.default,
                            torch.ops.aten.index_add_.default,
                            torch.ops.aten.scatter_add.default,
                            torch.ops.aten.scatter_add_.default,
                        }
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(hasattr(common, "_PermuteAlongDim"), reason="Relax installs its fallback only on pre-8161 MCore")
def test_gdn_cp_reorders_match_megatron_with_gather_backward(tmp_path):
    torch.multiprocessing.spawn(_compare, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_gdn_cp_preserves_native_implementation(monkeypatch):
    if not hasattr(common, "_PermuteAlongDim"):
        # Reproduce the upstream call sites on the pre-8161 CI image.
        monkeypatch.setattr(common, "_PermuteAlongDim", object(), raising=False)
        monkeypatch.delattr(gdn, "a2a_hp_to_cp")
    native = (gdn.a2a_cp_to_hp, common.a2a_hp_to_cp)
    gdn_cp.install()
    assert (gdn.a2a_cp_to_hp, common.a2a_hp_to_cp) == native


def test_build_a2a_tiled_runs_matches_reference_pack():
    for sections, cp_size in (
        ((8, 4, 2), 2),
        ((512, 512, 256, 16, 16), 4),
        ((600, 300, 40, 12), 4),
    ):
        perm = common._build_head_perm_for_split_sections(sections, cp_size, torch.device("cpu"))
        c_full = perm.numel()
        c_hp = c_full // cp_size
        src_starts, dst_ranks, dst_cols, lengths = gdn_cp._build_a2a_tiled_runs(
            perm.tolist(), c_hp, torch.device("cpu")
        )
        rows = 5
        x = torch.arange(rows * c_full, dtype=torch.int64).reshape(rows, c_full)
        expected = torch.cat(torch.split(x.index_select(-1, perm), c_hp, dim=-1), dim=0)
        actual = torch.full_like(expected, -1)
        for s0, r, d0, ln in zip(
            src_starts.tolist(), dst_ranks.tolist(), dst_cols.tolist(), lengths.tolist(), strict=True
        ):
            assert 0 < ln <= gdn_cp._LAST_DIM_TILE
            assert d0 + ln <= c_hp
            actual[r * rows : (r + 1) * rows, d0 : d0 + ln] = x[:, s0 : s0 + ln]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_thd_cp_perm_cache_reuses_and_invalidates_on_mutation(monkeypatch):
    cu = torch.tensor([0, 8, 24], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    calls = 0
    orig_build = common._build_thd_cp_a2a_perm

    def counting_build(cu_seqlens, cp_size, seq_len):
        nonlocal calls
        calls += 1
        return orig_build(cu_seqlens, cp_size, seq_len)

    monkeypatch.setattr(common, "_build_thd_cp_a2a_perm", counting_build)

    idx1, inv1 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    idx2, inv2 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    assert calls == 1
    assert idx2 is idx1 and inv2 is inv1

    # In-place mutation bumps tensor version and must invalidate the cache.
    cu[1] = 16
    idx3, inv3 = gdn_cp._get_thd_cp_a2a_perm(cu, 2, 24, packed)
    assert calls == 2
    ref_idx, ref_inv = orig_build(cu, 2, 24)
    torch.testing.assert_close(idx3, ref_idx, atol=0, rtol=0)
    torch.testing.assert_close(inv3, ref_inv, atol=0, rtol=0)

    # Different cp_size must also miss the cache.
    idx4, inv4 = gdn_cp._get_thd_cp_a2a_perm(cu, 4, 24, packed)
    assert calls == 3
    ref_idx4, ref_inv4 = orig_build(cu, 4, 24)
    torch.testing.assert_close(idx4, ref_idx4, atol=0, rtol=0)
    torch.testing.assert_close(inv4, ref_inv4, atol=0, rtol=0)


@pytest.mark.parametrize("drop_grad_idx", [None, 2])
def test_fused_gather_rows_and_split4_cpu_parity(drop_grad_idx):
    torch.manual_seed(42)
    sections = (12, 8, 3, 5)
    num_rows = 16
    idx = torch.randperm(num_rows)
    inv = torch.argsort(idx)
    x_ref = torch.randn(num_rows, 1, sum(sections), requires_grad=True)
    x_act = x_ref.detach().clone().requires_grad_(True)

    ref_outs = torch.split(x_ref.index_select(0, idx).transpose(0, 1), sections, dim=-1)
    act_outs = gdn_cp._FusedGatherRowsAndSplit4.apply(x_act, idx, inv, sections)
    for got, want in zip(act_outs, ref_outs, strict=True):
        assert got.is_contiguous()
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    weights = [torch.randn_like(t) for t in ref_outs]
    ref_loss = sum((t * w).sum() for i, (t, w) in enumerate(zip(ref_outs, weights, strict=True)) if i != drop_grad_idx)
    act_loss = sum((t * w).sum() for i, (t, w) in enumerate(zip(act_outs, weights, strict=True)) if i != drop_grad_idx)
    (ref_dx,) = torch.autograd.grad(ref_loss, x_ref)
    (act_dx,) = torch.autograd.grad(act_loss, x_act)
    torch.testing.assert_close(act_dx, ref_dx, atol=0, rtol=0)


def test_deferred_perm_wrapper_restores_state_on_error(monkeypatch):
    from types import SimpleNamespace

    seen_allow = []

    def boom(*_args, **_kwargs):
        seen_allow.append(gdn_cp._DEFERRED_PERM_STATE.allow)
        gdn_cp._DEFERRED_PERM_STATE.pending = ("sentinel", None, None)
        raise RuntimeError("boom")

    def prepare_blackwell(
        qkv, gate, A_log, dt_bias, batch, seq_len, beta, alpha, cp_size_headwise=1, grouped_qk=False
    ):
        return {}

    def prepare_common(qkv, gate, A_log, dt_bias, batch, seq_len, beta, alpha, cp_size_headwise=1):
        return {}

    wrapped = gdn_cp._make_forward_compute_wrapper(boom)
    blackwell_self = SimpleNamespace(
        gdn_pre_gated_delta_rule_fusion=False,
        config=SimpleNamespace(deterministic_mode=False),
        grouped_qk=True,
        _prepare_input_for_gated_delta_rule=prepare_blackwell,
    )
    common_self = SimpleNamespace(
        gdn_pre_gated_delta_rule_fusion=False,
        config=SimpleNamespace(deterministic_mode=False),
        _prepare_input_for_gated_delta_rule=prepare_common,
    )
    packed = PackedSeqParams(qkv_format="thd")
    fake_cuda = SimpleNamespace(is_cuda=True, device=torch.device("cpu"))

    # CPU input must not enable Blackwell-only deferred permutation.
    with pytest.raises(RuntimeError, match="boom"):
        wrapped(blackwell_self, torch.zeros(4, 1, 8), 1, 8, 2, None, 1, None, None, packed, None)
    # Hopper (SM90) must not enable Blackwell-only deferred permutation.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    with pytest.raises(RuntimeError, match="boom"):
        wrapped(blackwell_self, fake_cuda, 1, 8, 2, None, 1, None, None, packed, None)
    # Blackwell (SM100) without the Blackwell prepare interface must not enable it.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))
    with pytest.raises(RuntimeError, match="boom"):
        wrapped(common_self, fake_cuda, 1, 8, 2, None, 1, None, None, packed, None)
    # Blackwell (SM100) with the Blackwell prepare interface enables deferring and restores state on error.
    with pytest.raises(RuntimeError, match="boom"):
        wrapped(blackwell_self, fake_cuda, 1, 8, 2, None, 1, None, None, packed, None)

    assert seen_allow == [False, False, False, True]
    assert getattr(gdn_cp._DEFERRED_PERM_STATE, "allow", False) is False
    assert getattr(gdn_cp._DEFERRED_PERM_STATE, "pending", None) is None


@pytest.mark.parametrize(
    ("is_blackwell", "has_grouped_qk_attr", "prepare_accepts_grouped_qk"),
    [
        (False, False, False),
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_pre_gated_delta_rule_wrapper_blackwell_gate_and_fallback(
    monkeypatch, is_blackwell, has_grouped_qk_attr, prepare_accepts_grouped_qk
):
    from types import SimpleNamespace

    torch.manual_seed(7)
    sections = (12, 8, 2, 2)
    num_rows = 4
    qkvzba = torch.randn(num_rows, 1, sum(sections))
    idx = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    inv = torch.argsort(idx)

    orig_calls = []

    def orig_pre(_self, x, *_args, **_kwargs):
        orig_calls.append(x)
        return ("orig", x)

    prepare_calls = []

    def prepare_with_grouped(
        qkv, gate, A_log, dt_bias, batch, seq_len, beta, alpha, cp_size_headwise=1, grouped_qk=False
    ):
        prepare_calls.append((qkv, gate, beta, alpha, cp_size_headwise, grouped_qk))
        return {"q": qkv, "k": qkv, "v": qkv, "gate": gate, "beta": beta, "g": alpha}

    def prepare_without_grouped(qkv, gate, A_log, dt_bias, batch, seq_len, beta, alpha, cp_size_headwise=1):
        prepare_calls.append((qkv, gate, beta, alpha, cp_size_headwise, None))
        return {"q": qkv, "k": qkv, "v": qkv, "gate": gate, "beta": beta, "g": alpha}

    dummy_self = SimpleNamespace(
        config=SimpleNamespace(deterministic_mode=False, gdn_conv_pad_alignment=None),
        _get_feat_dim_split=lambda _cp: sections,
        value_head_dim=2,
        qk_dim_local_tp=4,
        v_dim_local_tp=4,
        conv1d=SimpleNamespace(weight=torch.ones(12, 1, 4), bias=None),
        conv_bias=False,
        activation="silu",
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        _prepare_input_for_gated_delta_rule=(
            prepare_with_grouped if prepare_accepts_grouped_qk else prepare_without_grouped
        ),
    )
    if has_grouped_qk_attr:
        dummy_self.grouped_qk = True

    monkeypatch.setattr(gdn_cp, "_is_blackwell_cuda_tensor", lambda _tensor: is_blackwell)
    monkeypatch.setattr(gdn, "get_parameter_local_cp", lambda param, **_kwargs: param, raising=False)
    monkeypatch.setattr(gdn, "causal_conv1d", lambda x, **_kwargs: (x, None), raising=False)

    wrapped = gdn_cp._make_pre_gated_delta_rule_wrapper(orig_pre)
    gdn_cp._DEFERRED_PERM_STATE.pending = (qkvzba, idx, inv)
    try:
        result = wrapped(dummy_self, qkvzba, 1, num_rows, 2, None)
    finally:
        gdn_cp._DEFERRED_PERM_STATE.pending = None

    assert getattr(gdn_cp._DEFERRED_PERM_STATE, "pending", None) is None
    expected_reordered = qkvzba.index_select(0, idx)
    expect_fused = is_blackwell and has_grouped_qk_attr and prepare_accepts_grouped_qk
    if not expect_fused:
        assert len(orig_calls) == 1 and not prepare_calls
        assert result[0] == "orig"
        torch.testing.assert_close(orig_calls[0], expected_reordered, atol=0, rtol=0)
    else:
        assert not orig_calls and len(prepare_calls) == 1
        got_qkv, got_gate, got_beta, got_alpha, got_cp, got_grouped = prepare_calls[0]
        want_qkv, want_gate, want_beta, want_alpha = torch.split(expected_reordered.transpose(0, 1), sections, dim=-1)
        torch.testing.assert_close(got_qkv, want_qkv, atol=0, rtol=0)
        torch.testing.assert_close(got_gate, want_gate.reshape(1, num_rows, -1, 2), atol=0, rtol=0)
        torch.testing.assert_close(got_beta, want_beta, atol=0, rtol=0)
        torch.testing.assert_close(got_alpha, want_alpha, atol=0, rtol=0)
        assert got_cp == 2 and got_grouped is True
        assert len(result) == 6
