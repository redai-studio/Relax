# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU regression checks for K3 hooks in the installed SGLang source."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def hooks():
    from sglang.srt.models import kimi_k3

    return kimi_k3


def _empty_layer(cls):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    return layer


@torch.no_grad()
@pytest.mark.parametrize("padding", [1, 8])
def test_k3_merged_reload_keeps_captured_storage(hooks, padding):
    merge = hooks._merge_weights_as_views
    mods = [torch.nn.Linear(4, n, bias=False) for n in (3, 2)]
    merged, _ = merge(mods, pad_rows_to=padding)
    captured = merged
    pointers = [mod.weight.data_ptr() for mod in mods]
    for value in (2.0, 5.0):
        for mod in mods:
            mod.weight.fill_(value)
        merged, _ = merge(mods, pad_rows_to=padding, target=merged)
        assert merged is captured
        assert [mod.weight.data_ptr() for mod in mods] == pointers
        torch.testing.assert_close(captured[:5], torch.full_like(captured[:5], value))
        assert torch.count_nonzero(captured[5:]) == 0


@torch.no_grad()
def test_k3_post_load_refreshes_mla_and_attn_residual_in_place(hooks):
    post_load = hooks.KimiK3LinearForCausalLM.post_load_weights
    attn = SimpleNamespace(
        kv_b_proj=torch.nn.Linear(4, 12, bias=False),
        qk_nope_head_dim=2,
        v_head_dim=1,
        w_kc=None,
        w_vc=None,
        _dcp_v_weights=None,
    )
    proj = torch.nn.Linear(4, 1, bias=False)
    norm = SimpleNamespace(weight=torch.ones(4))
    layer = SimpleNamespace(
        self_attn=attn,
        mlp=object(),
        use_attn_residuals=True,
        self_attention_res_proj=proj,
        self_attention_res_norm=norm,
        mlp_res_proj=proj,
        mlp_res_norm=norm,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(full_attention_layer_ids=[0]), model=SimpleNamespace(kda_dwdp=None, layers=[layer])
    )
    post_load(model)
    captured = [attn.w_kc, attn.w_vc, *proj._attn_res_cw_cache.values()]
    pointers = [tensor.data_ptr() for tensor in captured]
    strides = [tensor.stride() for tensor in captured]
    for value in (2.0, 5.0):
        attn.kv_b_proj.weight.fill_(value)
        proj.weight.fill_(value)
        norm.weight.fill_(3.0)
        post_load(model)
        updated = [attn.w_kc, attn.w_vc, *proj._attn_res_cw_cache.values()]
        assert [tensor.data_ptr() for tensor in updated] == pointers
        assert [tensor.stride() for tensor in updated] == strides
        for tensor in captured[:2]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value))
        for tensor in captured[2:]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value * 3))


@torch.no_grad()
def test_k3_fused_decode_reload_refreshes_captured_inputs(hooks):
    prepare = hooks.KimiK3DeltaAttention._prepare_fused_decode
    attn = SimpleNamespace(
        _k3_fused_decode_args=None,
        conv_weights=torch.ones(3 * 1536, 4),
        bias=torch.ones(3 * 1536),
        A_log=torch.ones(1, 1, 12, 1),
        dt_bias=torch.ones(1536),
    )
    model = SimpleNamespace(local_num_heads=12, attn=attn, o_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-5))
    prepare(model)
    captured = attn._k3_fused_decode_args
    pointers = [tensor.data_ptr() for tensor in captured[:-1]]
    for value in (2.0, 5.0):
        for tensor in (attn.conv_weights, attn.bias, attn.A_log, model.o_norm.weight):
            tensor.fill_(value)
        prepare(model)
        assert attn._k3_fused_decode_args is captured
        assert [tensor.data_ptr() for tensor in captured[:-1]] == pointers
        for tensor in captured[:-1]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value))


@torch.no_grad()
def test_k3_gate_weight_keeps_checkpoint_name_after_fusion(hooks):
    attn = _empty_layer(hooks.KimiK3DeltaAttention)
    attn.f_a_proj = torch.nn.Linear(4, 3, bias=False)
    attn.b_proj = torch.nn.Linear(4, 1, bias=False)
    attn.f_b_proj = torch.nn.Linear(3, 4, bias=False)
    attn.use_full_rank_gate, attn._bfa_uses_block_fp8 = True, False
    attn._bfa_uses_mxfp8 = False
    attn._bfa_w = None
    model = _empty_layer(hooks.KimiK3LinearForCausalLM)
    model.self_attn = attn
    model.config = SimpleNamespace(
        linear_attn_config={"use_full_rank_gate": True}, is_moe=False, num_hidden_layers=1, dsa_config=None
    )
    model.post_load_weights = attn._merge_bfa_weights
    attn._merge_bfa_weights()
    captured = attn._bfa_f_b_w
    pointer = captured.data_ptr()
    for value in (2.0, 5.0):
        loaded = model.load_weights([("self_attn.f_b_proj.weight", torch.full_like(attn.f_b_proj.weight, value))])
        assert "self_attn.f_b_proj.weight" in loaded
        assert captured.data_ptr() == pointer == attn._bfa_f_b_w.data_ptr()
        torch.testing.assert_close(captured, torch.full_like(captured, value))
    assert "self_attn.f_b_proj.weight" in dict(model.named_parameters())
    assert "self_attn._bfa_f_b_w" not in dict(model.named_parameters())


def test_k3_weight_update_defers_post_load_until_successful_end(hooks):
    calls = []
    model = _empty_layer(hooks.KimiK3LinearForCausalLM)
    model.config = SimpleNamespace(linear_attn_config=None, is_moe=False, num_hidden_layers=1, dsa_config=None)
    model.post_load_weights = lambda: calls.append("refresh")
    model.load_weights([])
    assert calls == ["refresh"]
    for _ in range(2):
        model.begin_weight_update()
        for _ in range(3):
            model.load_weights([])
        before = len(calls)
        model.end_weight_update()
        assert len(calls) == before + 1
        assert not model._relax_defer_post_load
    model.begin_weight_update()

    def fail():
        raise RuntimeError("post-load failed")

    model.post_load_weights = fail
    with pytest.raises(RuntimeError, match="post-load failed"):
        model.end_weight_update()
    assert model._relax_defer_post_load


def test_k3_post_load_warms_kda_once_per_kernel_signature(hooks, monkeypatch):
    import sys

    warmed, refreshed = [], []
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.fla.kda",
        SimpleNamespace(precompile_k3_recompute_w_u_kernel=lambda **kwargs: warmed.append(kwargs) or True),
    )
    attn = _empty_layer(hooks.KimiK3DeltaAttention)
    attn.local_num_heads = 12
    attn.o_proj = SimpleNamespace(weight=torch.ones(1, dtype=torch.bfloat16))
    attn.dt_bias = torch.ones(1)
    attn._merge_bfa_weights = lambda: refreshed.append("merge")
    attn._prepare_fused_decode = lambda: refreshed.append("decode")
    model = SimpleNamespace(
        config=SimpleNamespace(full_attention_layer_ids=[]),
        model=SimpleNamespace(
            kda_dwdp=None, layers=[SimpleNamespace(self_attn=attn, mlp=object(), use_attn_residuals=False)]
        ),
    )
    post_load = hooks.KimiK3LinearForCausalLM.post_load_weights
    for _ in range(3):
        post_load(model)
    assert len(warmed) == 1
    assert len(refreshed) == 6
    attn.o_proj.weight = torch.ones(1, dtype=torch.float32)
    post_load(model)
    assert len(warmed) == 2


def test_k3_runner_refreshes_checkpoint_layout_before_quantization(monkeypatch):
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.model_loader.loader import DefaultModelLoader

    calls = []
    model = torch.nn.Module()
    model.begin_weight_update = lambda: calls.append("begin")
    model.end_weight_update = lambda: calls.append("end")
    monkeypatch.setattr(weight_updater, "get_model", lambda: SimpleNamespace(weight_cache_mode="off"))
    restore = Mock(side_effect=lambda *_: calls.append("restore"))
    repack = Mock(side_effect=lambda *_: calls.append("repack"))
    monkeypatch.setattr(DefaultModelLoader, "restore_weights_before_loading", restore)
    monkeypatch.setattr(DefaultModelLoader, "postprocess_weights", repack)
    updater = weight_updater.WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=None,
        recapture_cuda_graph=None,
        get_model_runner=None,
    )
    runner = SimpleNamespace(device="cpu", model=model, weight_updater=updater)
    assert ModelRunner.post_process_weights(runner, restore_weights_before_load=True)[0]
    assert calls == ["begin", "restore"]
    assert ModelRunner.post_process_weights(runner, post_process_quantization=True)[0]
    assert calls == ["begin", "restore", "end", "repack"]

    # v1 reads the unpacked weights first and reopens deferred mode if repacking fails.
    repack.side_effect = RuntimeError("repack failed")
    with pytest.raises(RuntimeError, match="repack failed"):
        ModelRunner.post_process_weights(runner, post_process_quantization=True)
    assert calls[-2:] == ["end", "begin"]
