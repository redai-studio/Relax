# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the installed Kimi K3 hooks that refresh weights between rollouts."""

from __future__ import annotations

from importlib.util import find_spec
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
if find_spec("sglang") is None:
    pytest.skip("SGLang is not installed", allow_module_level=True)


@torch.no_grad()
@pytest.mark.parametrize("padding", [1, 8])
def test_k3_merged_reload_keeps_captured_storage(padding: int) -> None:
    from sglang.srt.models.kimi_k3 import _merge_weights_as_views

    mods = [torch.nn.Linear(4, n, bias=False) for n in (3, 2)]
    merged, _ = _merge_weights_as_views(mods, pad_rows_to=padding)
    captured = merged
    pointers = [mod.weight.data_ptr() for mod in mods]
    for value in (2.0, 5.0):
        for mod in mods:
            mod.weight.fill_(value)
        merged, _ = _merge_weights_as_views(mods, padding, merged)
        assert merged is captured
        assert [mod.weight.data_ptr() for mod in mods] == pointers
        torch.testing.assert_close(captured[:5], torch.full_like(captured[:5], value))
        assert torch.count_nonzero(captured[5:]) == 0


@torch.no_grad()
def test_k3_post_load_refreshes_mla_and_attn_residual_in_place() -> None:
    from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM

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
    KimiK3LinearForCausalLM.post_load_weights(model)
    captured = [attn.w_kc, attn.w_vc, *proj._attn_res_cw_cache.values()]
    pointers = [tensor.data_ptr() for tensor in captured]
    strides = [tensor.stride() for tensor in captured]
    for value in (2.0, 5.0):
        attn.kv_b_proj.weight.fill_(value)
        proj.weight.fill_(value)
        norm.weight.fill_(3.0)
        KimiK3LinearForCausalLM.post_load_weights(model)
        updated = [attn.w_kc, attn.w_vc, *proj._attn_res_cw_cache.values()]
        assert [tensor.data_ptr() for tensor in updated] == pointers
        assert [tensor.stride() for tensor in updated] == strides
        for tensor in captured[:2]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value))
        for tensor in captured[2:]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value * 3))


@torch.no_grad()
def test_k3_fused_decode_reload_refreshes_captured_inputs() -> None:
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

    attn = SimpleNamespace(
        _k3_fused_decode_args=None,
        conv_weights=torch.ones(3 * 1536, 4),
        bias=torch.ones(3 * 1536),
        A_log=torch.ones(1, 1, 12, 1),
        dt_bias=torch.ones(1536),
    )
    model = SimpleNamespace(local_num_heads=12, attn=attn, o_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-5))
    KimiK3DeltaAttention._prepare_fused_decode(model)
    captured = attn._k3_fused_decode_args
    pointers = [tensor.data_ptr() for tensor in captured[:-1]]
    for value in (2.0, 5.0):
        for tensor in (attn.conv_weights, attn.bias, attn.A_log, model.o_norm.weight):
            tensor.fill_(value)
        KimiK3DeltaAttention._prepare_fused_decode(model)
        assert attn._k3_fused_decode_args is captured
        assert [tensor.data_ptr() for tensor in captured[:-1]] == pointers
        for tensor in captured[:-1]:
            torch.testing.assert_close(tensor, torch.full_like(tensor, value))


@torch.no_grad()
def test_k3_gate_weight_keeps_checkpoint_name_after_fusion() -> None:
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3LinearForCausalLM

    from tests.backends.sglang.weight_loading_utils import empty_module

    attn = empty_module(KimiK3DeltaAttention)
    attn.f_a_proj = torch.nn.Linear(4, 3, bias=False)
    attn.b_proj = torch.nn.Linear(4, 1, bias=False)
    attn.f_b_proj = torch.nn.Linear(3, 4, bias=False)
    attn.use_full_rank_gate, attn._bfa_uses_block_fp8 = True, False
    attn._bfa_uses_mxfp8 = False
    attn._bfa_w = None
    model = empty_module(KimiK3LinearForCausalLM)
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


def test_k3_weight_update_defers_post_load_until_successful_end() -> None:
    from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM

    from tests.backends.sglang.weight_loading_utils import empty_module

    calls = []
    model = empty_module(KimiK3LinearForCausalLM)
    model.config = SimpleNamespace(linear_attn_config=None, is_moe=False, num_hidden_layers=1, dsa_config=None)
    model.post_load_weights = lambda: calls.append("refresh")
    model.load_weights([])
    assert calls == ["refresh"]
    for _ in range(2):
        model.begin_weight_update()
        before = len(calls)
        for _ in range(3):
            model.load_weights([])
            assert len(calls) == before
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


def test_k3_post_load_warms_kda_once_per_kernel_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.kernels.ops.attention.fla import kda
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3LinearForCausalLM

    from tests.backends.sglang.weight_loading_utils import empty_module

    warmed, refreshed = [], []
    monkeypatch.setattr(kda, "precompile_k3_recompute_w_u_kernel", lambda **kwargs: warmed.append(kwargs) or True)
    attn = empty_module(KimiK3DeltaAttention)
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
    for _ in range(3):
        KimiK3LinearForCausalLM.post_load_weights(model)
    assert len(warmed) == 1
    assert warmed[0]["num_heads"] == 12
    assert refreshed == ["merge", "decode"] * 3
    attn.o_proj.weight = torch.ones(1, dtype=torch.float32)
    KimiK3LinearForCausalLM.post_load_weights(model)
    assert [call["dtype"] for call in warmed] == [torch.bfloat16, torch.float32]


def test_k3_runner_orders_refresh_and_repack_and_recovers_on_failure() -> None:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    from tests.backends.sglang.weight_loading_utils import cpu_weight_runner

    calls = []
    model = torch.nn.Module()
    model.begin_weight_update = lambda: calls.append("begin")
    model.end_weight_update = lambda: calls.append("end")
    quant = UnquantizedLinearMethod()
    model.quant_method = quant
    quant.restore_weights_before_loading = lambda module: calls.append("restore")
    quant.process_weights_after_loading = lambda module: calls.append("repack")

    def fail(module):
        calls.append("failure")
        raise RuntimeError("repack failed")

    with cpu_weight_runner(model) as runner:
        assert runner.post_process_weights(restore_weights_before_load=True)[0]
        assert calls == ["begin", "restore"]
        assert runner.post_process_weights(post_process_quantization=True)[0]
        assert calls == ["begin", "restore", "end", "repack"]

        repack = quant.process_weights_after_loading
        quant.process_weights_after_loading = fail
        with pytest.raises(RuntimeError, match="repack failed"):
            runner.post_process_weights(post_process_quantization=True)
        assert calls[-3:] == ["end", "failure", "begin"]
        quant.process_weights_after_loading = repack
        assert runner.post_process_weights(post_process_quantization=True)[0]
        assert calls[-2:] == ["end", "repack"]
