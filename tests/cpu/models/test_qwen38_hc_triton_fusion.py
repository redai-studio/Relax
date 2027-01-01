# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU behavioral tests for HyperConnection fusion installer and dispatch
guards."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch


class _PretendCudaTensor(torch.Tensor):
    """CPU tensor reporting `is_cuda == True` for control-flow guard tests."""

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


class _PretendCudaParameter(torch.nn.Parameter):
    """CPU Parameter reporting `is_cuda == True` for control-flow guard
    tests."""

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


class _FakeNorm(torch.nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))
        self.eps = eps


class _FakeGatedResidualHC(torch.nn.Module):
    def __init__(self, width: int = 32, rank: int = 8, n: int = 4):
        super().__init__()
        self.n = n
        self.norm_eps = 1e-6
        self.hc_norm = _FakeNorm(width)
        self.input_mix_weight_down = torch.nn.Linear(width, rank, bias=False, dtype=torch.bfloat16)
        self.input_mix_weight_up = torch.nn.Linear(rank, width, bias=False, dtype=torch.bfloat16)
        self.block_inject_weight = torch.nn.Linear(width, n, bias=False, dtype=torch.bfloat16)
        self.orig_forward_calls = 0
        self.orig_bda_calls = 0

    def forward(self, hidden_states, mhc_recompute_manager=None, return_residual=True, output_slot=None):
        self.orig_forward_calls += 1
        return ("orig_forward", hidden_states)

    def fused_h_res_h_post_bda(
        self, h_res, original_residual, h_post, layer_output_with_bias, dropout_prob, training, fused, manager=None
    ):
        self.orig_bda_calls += 1
        return original_residual


def _install_fake_mcore(monkeypatch):
    ready_calls: list[list[torch.Tensor]] = []

    def _ensure_params_ready(params):
        ready_calls.append(list(params))

    class _HC(_FakeGatedResidualHC):
        pass

    class _Layer(torch.nn.Module):
        def __init__(self, width: int = 32, rank: int = 8):
            super().__init__()
            self.self_attention_hyper_connection = _HC(width=width, rank=rank)
            self.mlp_hyper_connection = _HC(width=width, rank=rank)
            self.per_layer_embedding = None

    class _Model(torch.nn.Module):
        def __init__(self, num_layers: int = 2, width: int = 32, rank: int = 8):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer(width=width, rank=rank) for _ in range(num_layers)])

    utils_mod = ModuleType("megatron.core.utils")
    utils_mod.ensure_params_ready = _ensure_params_ready

    hc_mod = ModuleType("megatron.core.transformer.hyper_connection")
    hc_mod.GatedResidualHyperConnection = _HC
    hc_mod.GatedResidualStreamNorm = _FakeNorm

    tl_mod = ModuleType("megatron.core.transformer.transformer_layer")
    tl_mod.HyperConnectionTransformerLayer = _Layer

    transformer_pkg = ModuleType("megatron.core.transformer")
    transformer_pkg.hyper_connection = hc_mod
    transformer_pkg.transformer_layer = tl_mod
    core_pkg = ModuleType("megatron.core")
    core_pkg.utils = utils_mod
    core_pkg.transformer = transformer_pkg
    megatron_pkg = ModuleType("megatron")
    megatron_pkg.core = core_pkg

    for name, mod in (
        ("megatron", megatron_pkg),
        ("megatron.core", core_pkg),
        ("megatron.core.utils", utils_mod),
        ("megatron.core.transformer", transformer_pkg),
        ("megatron.core.transformer.hyper_connection", hc_mod),
        ("megatron.core.transformer.transformer_layer", tl_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return _Model, _HC, ready_calls


def _pretend_cuda_weights(hc: _FakeGatedResidualHC) -> None:
    for mod in (hc.hc_norm, hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight):
        mod.weight = _PretendCudaParameter(mod.weight.detach().clone())


@pytest.mark.parametrize("setting", [None, "0"])
def test_install_qwen38_hc_fusions_default_off_does_not_patch(monkeypatch, setting):
    from relax.models.qwen3_8.ops.hc_triton_mix import install_qwen38_hc_fusions

    model_cls, hc_cls, _ = _install_fake_mcore(monkeypatch)
    if setting is None:
        monkeypatch.delenv("RELAX_QWEN38_HC_TRITON_MIX", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", setting)

    orig_fwd = hc_cls.forward
    orig_bda = hc_cls.fused_h_res_h_post_bda
    model = model_cls()
    assert install_qwen38_hc_fusions(model) == 0
    assert hc_cls.forward is orig_fwd
    assert hc_cls.fused_h_res_h_post_bda is orig_bda


def test_fused_hc_forward_dispatch_and_recompute_guards(monkeypatch):
    from relax.models.qwen3_8.ops import hc_triton_mix

    model_cls, _, ready_calls = _install_fake_mcore(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "0")
    model = model_cls(num_layers=1)
    hc_triton_mix.install_qwen38_hc_fusions(model)
    hc = model.layers[0].self_attention_hyper_connection
    _pretend_cuda_weights(hc)
    x = torch.zeros(4, 1, 32, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    block, inject, residual = object(), object(), object()
    monkeypatch.setattr(hc_triton_mix, "triton_mix_with_residual", lambda *args: (block, inject, residual))
    assert hc(x) == (block, None, inject, residual)
    assert len(ready_calls) == 1
    assert hc.orig_forward_calls == 0

    for key, value in (
        ("RELAX_QWEN38_HC_FUSED_MIX", "0"),
        ("RELAX_QWEN38_HC_TRITON_MIX", "0"),
        ("RELAX_QWEN38_HC_RECOMPUTE", "1"),
    ):
        with monkeypatch.context() as patch:
            patch.setenv(key, value)
            assert hc(x)[0] == "orig_forward"
            assert len(ready_calls) == 1


def test_fused_mix_with_residual_checks_shape_before_hooks(monkeypatch):
    from relax.models.qwen3_8.ops import hc_fused_mix

    model_cls, _, ready_calls = _install_fake_mcore(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "0")
    model = model_cls(num_layers=1)
    hc = model.layers[0].self_attention_hyper_connection
    hook_calls: list[int] = []

    def _pre_forward_param_unshard(module, args, kwargs):
        hook_calls.append(1)

    hc.hc_norm.register_forward_pre_hook(_pre_forward_param_unshard, with_kwargs=True)
    x_bad_batch = torch.zeros(4, 2, 32, dtype=torch.bfloat16)
    assert hc_fused_mix.fused_mix_with_residual(hc, x_bad_batch) is None
    assert not hook_calls
    assert not ready_calls


def test_fused_bda_guards_mfsdp_hooks_fused_mix_and_empty_storage(monkeypatch):
    from relax.models.qwen3_8.ops import hc_combine, hc_triton_mix

    model_cls, _, ready_calls = _install_fake_mcore(monkeypatch)
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_COMBINE", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "0")

    model = model_cls(num_layers=2, width=32, rank=8)
    params_before = set(model.state_dict().keys())
    linked = hc_triton_mix.install_qwen38_hc_fusions(model)
    assert linked == 3
    assert set(model.state_dict().keys()) == params_before

    attn_hc = model.layers[0].self_attention_hyper_connection
    mlp_hc = model.layers[0].mlp_hyper_connection
    _pretend_cuda_weights(mlp_hc)
    mlp_hc.norm_eps = 1e-4
    del mlp_hc.hc_norm.eps
    combine_calls: list[torch.Tensor] = []

    def _fake_combine_with_next_norm(res, out, post, w, n, eps):
        assert eps == mlp_hc.norm_eps
        assert ready_calls[-1][0] is w
        combine_calls.append(w)
        return res

    monkeypatch.setattr(hc_combine, "combine_with_next_norm", _fake_combine_with_next_norm)

    res = torch.zeros(4, 1, 32, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    sub_out = torch.zeros(4, 1, 8, dtype=torch.bfloat16).as_subclass(_PretendCudaTensor)
    h_post = torch.ones(4, 1, 4, dtype=torch.float32).as_subclass(_PretendCudaTensor)

    # A valid DDP-like path publishes the next norm weight before the fused read.
    attn_hc.fused_h_res_h_post_bda(None, res, h_post, (sub_out, None), 0.0, True, True)
    assert len(combine_calls) == 1
    assert combine_calls[-1] is mlp_hc.hc_norm.weight
    assert len(ready_calls) == 1
    assert hc_triton_mix._prefused_norm_slot.get() is None

    def assert_fallback(residual=res, post=h_post, output=sub_out):
        before = attn_hc.orig_bda_calls
        result = attn_hc.fused_h_res_h_post_bda(None, residual, post, (output, None), 0.0, True, True)
        assert result is residual
        assert attn_hc.orig_bda_calls == before + 1
        assert len(combine_calls) == 1

    for key, value in (
        ("RELAX_QWEN38_HC_FUSED_MIX", "0"),
        ("RELAX_QWEN38_HC_FUSED_COMBINE", "0"),
        ("RELAX_QWEN38_HC_TRITON_MIX", "0"),
        ("RELAX_QWEN38_HC_RECOMPUTE", "1"),
    ):
        with monkeypatch.context() as patch:
            patch.setenv(key, value)
            assert_fallback()

    with monkeypatch.context() as patch:
        patch.setattr(mlp_hc.hc_norm.weight, "_megatron_fsdp_model", object(), raising=False)
        assert_fallback()

    with mlp_hc.input_mix_weight_down.register_forward_pre_hook(lambda m, a: a):
        assert_fallback()

    assert_fallback(res.expand(-1, 2, -1), h_post.expand(-1, 2, -1), sub_out.expand(-1, 2, -1))
    assert len(ready_calls) == 1

    # Publication can leave the norm weight misaligned or with released storage.
    mlp_hc.hc_norm.weight = _PretendCudaParameter(torch.zeros(33, dtype=torch.bfloat16)[1:])
    assert mlp_hc.hc_norm.weight.data_ptr() % 16 != 0
    assert_fallback()
    mlp_hc.hc_norm.weight = _PretendCudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    mlp_hc.hc_norm.weight.untyped_storage().resize_(0)
    assert mlp_hc.hc_norm.weight.numel() == 32
    assert mlp_hc.hc_norm.weight.untyped_storage().nbytes() == 0
    assert_fallback()
