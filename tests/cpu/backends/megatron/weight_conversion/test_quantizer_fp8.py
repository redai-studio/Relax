# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the FP8 ``modules_to_not_convert`` (ignore-list) quantization
path.

The commit that added Qwen3.6 multimodal QAT support introduced an ignore-list
based FP8 quantizer: when ``quantization_config`` carries ``modules_to_not_convert``
the converter quantizes *every* 2-D float weight except the modules named in that
list. HF checkpoints store routed experts fused (``...experts.<i>.gate_proj``), so
``_checkpoint_module_name`` maps those back to the fused HF module name
(``...experts.gate_up_proj`` / ``.down_proj``) used inside the ignore list.

We stub the triton FP8 kernel and the sglang deps so the module imports without a
GPU, and test filtering independently of the quantization kernels.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# Import quantizer_fp8 with its heavy ancestors / leaf deps stubbed so it loads
# without triton, sglang, or the real weight_conversion package __init__.
# ---------------------------------------------------------------------------

_MODULE_NAME = "relax.backends.megatron.weight_conversion.processors.quantizer_fp8"
_SOURCE = (
    pathlib.Path(__file__).resolve().parents[5]
    / "relax/backends/megatron/weight_conversion/processors/quantizer_fp8.py"
)

_STUB_PACKAGES = [
    "relax.backends",
    "relax.backends.megatron",
    "relax.backends.megatron.kernels",
    "relax.backends.megatron.kernels.fp8_kernel",
    "relax.backends.megatron.sglang",
    "relax.backends.megatron.weight_conversion",
    "relax.backends.megatron.weight_conversion.processors",
]


def _load_module():
    saved = {name: sys.modules.get(name) for name in _STUB_PACKAGES}
    for name in _STUB_PACKAGES:
        sys.modules[name] = MagicMock()
    try:
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


qf = _load_module()


# ---------------------------------------------------------------------------
# Online weight-scale policy: stock TE blockwise recipe vs checkpoint metadata
# ---------------------------------------------------------------------------


class TestResolveOnlineWeightScaleFormat:
    _BLOCK = [128, 128]

    def test_bf16_defaults_to_pre_5392_ordinary_scales(self, monkeypatch):
        monkeypatch.delenv("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", raising=False)

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8=None, fp8_recipe="delayed"), "ue8m0", self._BLOCK, pack_ue8m0=False
        )

        assert resolved is None

    def test_bf16_can_opt_in_to_checkpoint_ue8m0_grid(self, monkeypatch):
        monkeypatch.setenv("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", "1")

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8=None, fp8_recipe="delayed"), "ue8m0", self._BLOCK, pack_ue8m0=False
        )

        assert resolved == "ue8m0"

    def test_bf16_rejects_invalid_ue8m0_grid_switch(self, monkeypatch):
        monkeypatch.setenv("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", "yes")

        with pytest.raises(ValueError, match="must be 0 or 1"):
            qf._resolve_online_weight_scale_fmt(
                SimpleNamespace(fp8=None, fp8_recipe="delayed"), "ue8m0", self._BLOCK, pack_ue8m0=False
            )

    def test_blockwise_fp32_scales_override_checkpoint_ue8m0(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        monkeypatch.setenv("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", "not-read-by-fp8")
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), "ue8m0", self._BLOCK, pack_ue8m0=False
        )

        assert resolved is None

    def test_blockwise_pow2_scales_keep_checkpoint_ue8m0(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "0")

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), "ue8m0", self._BLOCK, pack_ue8m0=False
        )

        assert resolved == "ue8m0"

    @pytest.mark.parametrize("bf16_switch", ["0", "1", "not-read-by-fp8"])
    def test_custom_recipe_does_not_follow_bf16_or_stock_blockwise_policy(self, monkeypatch, bf16_switch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        monkeypatch.setenv("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", bf16_switch)

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8="e4m3", fp8_recipe="custom"), "ue8m0", self._BLOCK, pack_ue8m0=False
        )

        assert resolved == "ue8m0"

    def test_existing_ordinary_scale_format_is_unchanged(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        monkeypatch.setattr(
            qf,
            "should_deepgemm_weight_requant_ue8m0",
            lambda **_: (_ for _ in ()).throw(AssertionError("runtime check must not run")),
        )

        resolved = qf._resolve_online_weight_scale_fmt(
            SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), None, self._BLOCK, pack_ue8m0=False
        )

        assert resolved is None

    def test_blockwise_fp32_scales_require_matching_block_shape(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")

        with pytest.raises(RuntimeError, match="requires a 128x128 online weight block"):
            qf._resolve_online_weight_scale_fmt(
                SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), "ue8m0", [64, 128], pack_ue8m0=False
            )

    def test_blockwise_fp32_scales_reject_packed_ue8m0_runtime(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        with pytest.raises(RuntimeError, match="requires packed UE8M0 scales"):
            qf._resolve_online_weight_scale_fmt(
                SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), "ue8m0", self._BLOCK, pack_ue8m0=True
            )

    def test_blockwise_fp32_scales_require_runtime_capability_check(self, monkeypatch):
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", None)

        with pytest.raises(RuntimeError, match="runtime capability check is unavailable"):
            qf._resolve_online_weight_scale_fmt(
                SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise"), "ue8m0", self._BLOCK, pack_ue8m0=False
            )


# ---------------------------------------------------------------------------
# _checkpoint_module_name: HF fused-module name resolution
# ---------------------------------------------------------------------------


class TestCheckpointModuleName:
    @pytest.mark.parametrize(
        "hf_name, expected",
        [
            # split expert projections collapse to the fused HF module name
            ("model.layers.0.mlp.experts.3.gate_proj.weight", "model.layers.0.mlp.experts.gate_up_proj"),
            ("model.layers.0.mlp.experts.3.up_proj.weight", "model.layers.0.mlp.experts.gate_up_proj"),
            ("model.layers.0.mlp.experts.3.down_proj.weight", "model.layers.0.mlp.experts.down_proj"),
            # multi-digit expert index
            ("m.mlp.experts.127.down_proj.weight", "m.mlp.experts.down_proj"),
            # non-expert weights just get the ``.weight`` suffix stripped
            ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj"),
            ("model.embed_tokens.weight", "model.embed_tokens"),
            # names without a ``.weight`` suffix are returned as the module itself
            ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj"),
            # ``.weight`` stripping happens before the expert regex match
            ("m.mlp.experts.1.up_proj", "m.mlp.experts.gate_up_proj"),
        ],
    )
    def test_names(self, hf_name, expected):
        assert qf._checkpoint_module_name(hf_name) == expected

    def test_shared_experts_are_not_treated_as_routed(self):
        # ``shared_experts`` (plural, no numeric index) must not match the routed
        # expert regex; it stays a plain module name.
        name = "model.layers.0.mlp.shared_experts.gate_proj.weight"
        assert qf._checkpoint_module_name(name) == "model.layers.0.mlp.shared_experts.gate_proj"


# ---------------------------------------------------------------------------
# _quantize_params_fp8_by_ignore_list: filtering logic
# ---------------------------------------------------------------------------


class TestQuantizeByIgnoreList:
    @staticmethod
    def _stub_quantize_param(name, param):
        """Deterministic marker so we can assert *which* params were
        quantized."""
        return [(name, "Q"), (name.replace(".weight", ".weight_scale"), "S")]

    def _run(self, params, ignore):
        return qf._quantize_params_fp8_by_ignore_list(params, set(ignore), self._stub_quantize_param)

    def test_quantizes_eligible_and_passes_through_rest(self):
        w2d = torch.zeros(4, 4, dtype=torch.float32)
        bf16 = torch.zeros(4, 4, dtype=torch.bfloat16)
        params = [
            ("m.experts.0.gate_proj.weight", w2d),  # eligible -> quantized
            ("m.self_attn.k_proj.weight", bf16),  # eligible (bf16) -> quantized
            ("m.experts.0.up_proj.weight", w2d),  # ignored via fused name -> passthrough
            ("m.norm.weight", torch.zeros(4)),  # 1-D -> passthrough
            ("m.self_attn.q_proj.bias", w2d),  # not ``.weight`` -> passthrough
            ("m.int.weight", torch.zeros(4, 4, dtype=torch.int8)),  # non-float -> passthrough
        ]
        # ignore the fused gate_up module -> up_proj (and gate_proj) map into it.
        out = self._run(params, ignore={"m.experts.gate_up_proj"})
        out_map = dict(out)

        # gate_proj is quantized only if NOT ignored; here gate_up_proj IS ignored,
        # so BOTH gate_proj and up_proj pass through untouched.
        assert ("m.experts.0.gate_proj.weight", w2d) in out
        assert ("m.experts.0.up_proj.weight", w2d) in out
        # k_proj is eligible and not ignored -> quantized (marker + scale emitted)
        assert out_map["m.self_attn.k_proj.weight"] == "Q"
        assert out_map["m.self_attn.k_proj.weight_scale"] == "S"
        # passthroughs keep their original tensor objects
        assert ("m.norm.weight", params[3][1]) in out
        assert ("m.self_attn.q_proj.bias", w2d) in out
        assert ("m.int.weight", params[5][1]) in out

    def test_ignore_list_targets_fused_expert_name(self):
        w2d = torch.zeros(2, 2, dtype=torch.float32)
        params = [
            ("m.experts.0.gate_proj.weight", w2d),
            ("m.experts.0.down_proj.weight", w2d),
        ]
        # Only down_proj is protected; gate_proj should still be quantized.
        out = dict(self._run(params, ignore={"m.experts.down_proj"}))
        assert out["m.experts.0.gate_proj.weight"] == "Q"
        assert out["m.experts.0.down_proj.weight"] is w2d  # passthrough

    def test_empty_ignore_quantizes_all_eligible(self):
        w2d = torch.zeros(2, 2, dtype=torch.float32)
        params = [("m.experts.0.gate_proj.weight", w2d), ("m.experts.0.down_proj.weight", w2d)]
        out = dict(self._run(params, ignore=set()))
        assert out["m.experts.0.gate_proj.weight"] == "Q"
        assert out["m.experts.0.down_proj.weight"] == "Q"

    def test_parent_ignore_preserves_children_without_matching_sibling_prefix(self):
        weight = torch.zeros(2, 2, dtype=torch.bfloat16)
        params = [
            ("model.vision.encoder.proj.weight", weight),
            ("model.vision_adapter.proj.weight", weight),
            ("model.layers.0.mlp.experts.3.up_proj.weight", weight),
        ]
        out = dict(self._run(params, ignore={"model.vision", "model.layers.0.mlp"}))

        assert out["model.vision.encoder.proj.weight"] is weight
        assert out["model.layers.0.mlp.experts.3.up_proj.weight"] is weight
        assert out["model.vision_adapter.proj.weight"] == "Q"


# ---------------------------------------------------------------------------
# quantize_params_fp8: dispatch into the ignore-list path
# ---------------------------------------------------------------------------


class TestDispatch:
    _BASE_CONFIG = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic"}

    def test_routes_to_ignore_list_when_present(self, monkeypatch):
        recorded = {}

        def _recorder(converted, ignore_set, quantize):
            recorded["args"] = (converted, ignore_set)
            return "SENTINEL"

        monkeypatch.setattr(qf, "_quantize_params_fp8_by_ignore_list", _recorder)

        converted = [("m.experts.0.gate_proj.weight", torch.zeros(2, 2))]
        config = {**self._BASE_CONFIG, "modules_to_not_convert": ["a.b", "c.d"], "weight_block_size": [128, 128]}

        result = qf.quantize_params_fp8(
            args=None, megatron_name="whatever", converted_named_params=converted, quantization_config=config
        )

        assert result == "SENTINEL"
        got_converted, got_ignore = recorded["args"]
        assert got_converted is converted
        assert got_ignore == {"a.b", "c.d"}  # list -> set

    @pytest.mark.parametrize("ignore", [[], ["model.embed_tokens"]])
    def test_blockwise_fp32_scale_policy_reaches_quantizer(self, monkeypatch, ignore):
        recorded = {}

        def _recorder(name, param, weight_block_size, scale_fmt, *, pack_ue8m0):
            assert not pack_ue8m0
            recorded["args"] = (name, param, weight_block_size, scale_fmt)
            return [(name, "Q")]

        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
        monkeypatch.setattr(qf, "_quantize_param", _recorder)
        weight = torch.zeros(128, 128, dtype=torch.bfloat16)
        name = "model.layers.0.self_attn.o_proj.weight"
        config = {
            **self._BASE_CONFIG,
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0",
            "modules_to_not_convert": ignore,
        }

        result = qf.quantize_params_fp8(
            args=SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise", sglang_fp8_gemm_runner_backend="triton"),
            megatron_name="module.module.decoder.layers.0.self_attention.linear_proj.weight",
            converted_named_params=[(name, weight)],
            quantization_config=config,
        )

        assert result == [(name, "Q")]
        got_name, got_weight, got_block, got_scale_fmt = recorded["args"]
        assert got_name == name
        assert got_weight is weight
        assert got_block == [128, 128]
        assert got_scale_fmt is None

    def test_empty_ignore_list_uses_legacy_path(self, monkeypatch):
        # An empty ``modules_to_not_convert`` is falsy -> legacy per-name matching.
        marker = object()

        def _should_not_run(*_a, **_k):
            raise AssertionError("ignore-list path must not be taken for empty list")

        monkeypatch.setattr(qf, "_quantize_params_fp8_by_ignore_list", _should_not_run)
        config = {**self._BASE_CONFIG, "modules_to_not_convert": []}

        # A non-matching megatron name returns the params unchanged (legacy behaviour).
        converted = [("unmatched", marker)]
        out = qf.quantize_params_fp8(
            args=None,
            megatron_name="not.a.decoder.layer",
            converted_named_params=converted,
            quantization_config=config,
        )
        assert out is converted

    def test_no_key_uses_legacy_path(self, monkeypatch):
        monkeypatch.setattr(
            qf,
            "_quantize_params_fp8_by_ignore_list",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called")),
        )
        converted = [("x", object())]
        out = qf.quantize_params_fp8(
            args=None,
            megatron_name="not.a.decoder.layer",
            converted_named_params=converted,
            quantization_config=dict(self._BASE_CONFIG),
        )
        assert out is converted


# ---------------------------------------------------------------------------
# _quantize_param: quantization grid vs runtime scale storage
# ---------------------------------------------------------------------------


class TestQuantizeParamScaleFormat:
    _NAME = "model.layers.0.self_attn.q_proj.weight"
    _BLOCK = [128, 128]

    def _convert(self, scale_fmt=None):
        weight = torch.ones(128, 128, dtype=torch.bfloat16)
        config = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": self._BLOCK,
            "scale_fmt": scale_fmt,
            "modules_to_not_convert": ["lm_head"],
        }
        return dict(
            qf.quantize_params_fp8(
                SimpleNamespace(fp8="e4m3", sglang_dtype="auto", sglang_fp8_gemm_runner_backend="auto"),
                "unused",
                [(self._NAME, weight)],
                config,
            )
        )

    def test_ue8m0_grid_is_used_on_hopper_without_packing(self, monkeypatch):
        qweight = torch.ones(128, 128, dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, 1, dtype=torch.float32)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)
        monkeypatch.setattr(qf, "quant_weight_ue8m0", lambda *_a, **_k: (qweight, scale))
        monkeypatch.setattr(
            qf,
            "blockwise_cast_to_fp8_triton",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must preserve the UE8M0 grid")),
        )
        monkeypatch.setattr(
            qf,
            "transform_scale_ue8m0",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Hopper stores FP32 scales")),
        )

        out = self._convert(scale_fmt="ue8m0")

        assert out[self._NAME] is qweight
        assert out[self._NAME.replace(".weight", ".weight_scale_inv")] is scale

    def test_blackwell_runtime_packs_ue8m0_scale(self, monkeypatch):
        qweight = torch.ones(128, 128, dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, 1, dtype=torch.float32)
        packed = torch.ones(1, 1, dtype=torch.int32)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
        monkeypatch.setattr(qf, "quant_weight_ue8m0", lambda *_a, **_k: (qweight, scale))
        monkeypatch.setattr(qf, "transform_scale_ue8m0", lambda value, mn: packed)

        out = self._convert()

        assert out[self._NAME] is qweight
        assert out[self._NAME.replace(".weight", ".weight_scale_inv")] is packed

    def test_qwen3_4b_packed_scale_is_contiguous_for_broadcast(self, monkeypatch):
        # DeepGEMM returns an MN-major view for the 9728 x 2560 gate projection.
        weight = torch.zeros(9728, 2560, dtype=torch.bfloat16)
        qweight = weight.to(torch.float8_e4m3fn)
        packed = torch.arange(5 * 9728, dtype=torch.int32).view(5, 9728).mT
        monkeypatch.setattr(qf, "quant_weight_ue8m0", lambda *a, **kw: (qweight, torch.ones(76, 20)))
        monkeypatch.setattr(qf, "transform_scale_ue8m0", lambda scale, mn: packed)

        out = dict(qf._quantize_param(self._NAME, weight, self._BLOCK, pack_ue8m0=True))
        scale = out[self._NAME + "_scale_inv"]
        assert out[self._NAME] is qweight
        assert qweight.is_contiguous()
        assert scale.is_contiguous()
        torch.testing.assert_close(scale, packed)

    def test_plain_scale_config_keeps_legacy_quantizer(self, monkeypatch):
        qweight = torch.ones(128, 128, dtype=torch.float8_e4m3fn)
        scale = torch.ones(1, 1, dtype=torch.float32)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)
        monkeypatch.setattr(qf, "blockwise_cast_to_fp8_triton", lambda *_a, **_k: (qweight, scale))
        monkeypatch.setattr(
            qf,
            "quant_weight_ue8m0",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("plain scales use the legacy path")),
        )

        out = self._convert()

        assert out[self._NAME] is qweight
        assert out[self._NAME.replace(".weight", ".weight_scale_inv")] is scale


class TestReceiverScaleLayout:
    _CONFIG = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}

    @pytest.mark.parametrize(
        "module,dense,moe,a2a,packed",
        [
            ("mlp", "deep_gemm", "triton", "none", True),
            ("mlp", "triton", "deep_gemm", "none", False),
            ("mlp.shared_experts", "triton", "deep_gemm", "none", False),
            ("mlp.experts.0", "triton", "deep_gemm", "none", True),
            ("mlp.experts.0", "deep_gemm", "triton", "deepep", False),
            ("mlp.experts.0", "auto", "auto", "none", False),
            ("mlp.experts.0", "triton", "auto", "deepep", True),
        ],
    )
    def test_runner_selects_scale_storage(self, monkeypatch, module, dense, moe, a2a, packed):
        args = SimpleNamespace(
            sglang_fp8_gemm_runner_backend=dense,
            sglang_moe_runner_backend=moe,
            sglang_moe_a2a_backend=a2a,
            sglang_dtype="bfloat16",
        )
        config = dict(self._CONFIG, modules_to_not_convert=["lm_head"]) if ".experts." in module else self._CONFIG
        weight = torch.zeros(3072, 1024, dtype=torch.bfloat16)
        plain = torch.ones(24, 8)
        transformed = torch.ones(3072, 2, dtype=torch.int32)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **kw: True)
        monkeypatch.setattr(qf, "blockwise_cast_to_fp8_triton", lambda *_: (weight, plain))
        monkeypatch.setattr(qf, "quant_weight_ue8m0", lambda *a, **kw: (weight, plain))
        monkeypatch.setattr(qf, "transform_scale_ue8m0", lambda scale, mn: transformed)
        name = f"model.layers.0.{module}.gate_proj.weight"
        key = f"module.module.decoder.layers.0.{module}.linear_fc1.weight"
        result = dict(qf.quantize_params_fp8(args, key, [(name, weight)], config))
        assert result[name + "_scale_inv"] is (transformed if packed else plain)

    @pytest.mark.parametrize(
        "module,dtype,shape,block,expected_dtype",
        [
            ("mlp", "float16", (128, 128), 128, torch.float16),
            ("mlp", "auto", (96, 128), 128, torch.bfloat16),
            ("mlp.experts.0", "float16", (128, 192), 128, torch.bfloat16),
            ("mlp", "auto", (128, 128), 64, None),
        ],
    )
    def test_receiver_eligibility_inputs(self, monkeypatch, module, dtype, shape, block, expected_dtype):
        # SGLang owns the alignment and dtype checks. Exercise its fallback decision.
        args = SimpleNamespace(
            sglang_fp8_gemm_runner_backend="auto",
            sglang_dtype=dtype,
            sglang_moe_runner_backend="deep_gemm",
            sglang_moe_a2a_backend="none",
        )
        check = MagicMock(return_value=False)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", check)
        weight = torch.zeros(shape, dtype=torch.bfloat16)
        assert not qf._requires_packed_ue8m0(f"m.{module}.up_proj.weight", weight, [block, 128], args, {})
        if expected_dtype is None:
            check.assert_not_called()
        else:
            check.assert_called_once_with(
                weight_block_size=[128, 128], output_dtype=expected_dtype, weight_shape=shape
            )

    def test_receiver_groups_must_agree_on_storage_not_runner(self, monkeypatch, tmp_path):
        import json

        pytest.importorskip("sglang.srt.configs.model_config")
        from relax.utils.quant_cast import resolve_receiver_quantization_config

        checkpoint = {"text_config": {"dtype": "float16", "quantization_config": self._CONFIG}}
        (tmp_path / "config.json").write_text(json.dumps(checkpoint))
        args = SimpleNamespace(
            hf_checkpoint=str(tmp_path), fp16=False, sglang_dtype="auto", sglang_fp8_gemm_runner_backend="deep_gemm"
        )
        groups = [(name, str(tmp_path), None, None) for name in ("prefill", "decode")]
        overrides = {"decode": {"dtype": "bfloat16", "fp8_gemm_runner_backend": "triton"}}
        param = torch.ones(128, 128, dtype=torch.bfloat16)
        name = "module.module.decoder.layers.0.self_attention.linear_proj.weight"
        converted = [("model.layers.0.self_attn.o_proj.weight", param)]
        monkeypatch.setattr(
            qf, "should_deepgemm_weight_requant_ue8m0", lambda **kw: kw["output_dtype"] == torch.bfloat16
        )
        monkeypatch.setattr(qf, "blockwise_cast_to_fp8_triton", lambda *_: (param, torch.ones(1, 1)))
        # FP16 DeepGEMM fallback and BF16 Triton both consume plain scales.
        resolved = resolve_receiver_quantization_config(args, None, groups, engine_overrides=overrides)
        assert qf.quantize_params_fp8(args, name, converted, resolved)[1][1].dtype == torch.float32
        overrides["decode"]["fp8_gemm_runner_backend"] = "deep_gemm"
        resolved = resolve_receiver_quantization_config(args, None, groups, engine_overrides=overrides)
        with pytest.raises(ValueError, match="different FP8 scale layouts"):
            qf.quantize_params_fp8(args, name, converted, resolved)


class TestHybridInnerLayerAllowlist:
    _FP8_CONFIG = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    _ARGS = SimpleNamespace(
        sglang_fp8_gemm_runner_backend="auto",
        sglang_moe_runner_backend="auto",
        sglang_moe_a2a_backend="none",
        sglang_dtype="bfloat16",
    )

    @pytest.mark.parametrize(
        ("megatron_name", "hf_name", "expected_quantized"),
        [
            (
                "module.module.decoder.layers.0.inner_layer.self_attention.linear_kv_proj.weight",
                "layers.0.attn.wkv.weight",
                True,
            ),
            (
                "module.module.decoder.layers.4.inner_layer.self_attention.core_attention.indexer.linear_wq_b.weight",
                "layers.2.attn.indexer.wq_b.weight",
                True,
            ),
            (
                "module.module.decoder.layers.1.inner_layer.mlp.experts.linear_fc1.weight0",
                "layers.0.ffn.experts.0.w1.weight",
                True,
            ),
            (
                "module.module.decoder.layers.1.inner_layer.mlp.shared_experts.linear_fc1.weight",
                "layers.0.ffn.shared_experts.w1.weight",
                True,
            ),
            (
                "module.module.mtp.layers.0.mtp_model_layer.layers.0.inner_layer.self_attention.linear_proj.weight",
                "mtp.0.attn.wo_b.weight",
                True,
            ),
            (
                "module.module.mtp.layers.0.mtp_model_layer.self_attention.wq_b.weight",
                "model.layers.61.self_attn.indexer.wq_b.weight",
                True,
            ),
            (
                "module.module.mtp.layers.0.transformer_layer.self_attention.linear_proj.weight",
                "model.layers.61.self_attn.o_proj.weight",
                True,
            ),
            (
                "module.module.language_model.decoder.layers.0.inner_layer.self_attention.linear_q_up_proj.weight",
                "language_model.layers.0.self_attn.q_b_proj.weight",
                True,
            ),
            (
                "module.module.language_model.mtp.layers.0.mtp_model_layer.layers.0.inner_layer.mlp.experts.linear_fc2.weight3",
                "language_model.mtp.0.mlp.experts.3.down_proj.weight",
                True,
            ),
            ("module.module.decoder.layers.0.hyper_connection.mapping_proj.weight", "layers.0.hc_attn_fn", False),
            (
                "module.module.decoder.layers.0.inner_layer.self_attention.linear_o_group_proj",
                "layers.0.attn.wo_a.weight",
                False,
            ),
            (
                "module.module.decoder.layers.4.inner_layer.self_attention.core_attention.compressor.linear_wkv.weight",
                "layers.2.attn.compressor.wkv.weight",
                False,
            ),
            (
                "module.module.vision_model.decoder.layers.0.self_attention.linear_qkv.weight",
                "visual.blocks.0.attn.qkv.weight",
                False,
            ),
            (
                "module.module.decoder.layers.1.inner_layer.mlp.experts.linear_fc1.weight0.extra",
                "layers.0.ffn.experts.0.w1.extra",
                False,
            ),
        ],
    )
    def test_hybrid_and_mtp_allowlist(self, monkeypatch, megatron_name, hf_name, expected_quantized):
        weight = torch.zeros(128, 128, dtype=torch.bfloat16)
        monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: False)
        monkeypatch.setattr(qf, "_quantize_param", lambda name, *_a, **_k: [(name, "Q")])
        out = qf.quantize_params_fp8(self._ARGS, megatron_name, [(hf_name, weight)], self._FP8_CONFIG)
        assert out == ([(hf_name, "Q")] if expected_quantized else [(hf_name, weight)])


def test_qwen_routed_fp8_matches_native_and_shard_exports(monkeypatch):
    config = dict(
        quant_method="fp8",
        fmt="e4m3",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        routed_experts_only=True,
        modules_to_not_convert=[
            "re:.*experts",
            "layers.*.mlp.experts",
            "*",
            "visual",
            "vision_model",
            "lm_head",
            "embed_tokens",
            "self_attn",
            "linear_attn",
            "indexer",
            "ple",
            "mlp.gate",
            "mlp.shared_expert",
            "mlp.shared_expert_gate",
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "hyper_connection_mixer",
            "mtp",
            "mtp.layers.0.mlp.experts",
        ],
    )
    weight = torch.ones(128, 128, dtype=torch.bfloat16)
    scale = torch.full((1, 1), 0.375)
    cast = MagicMock(return_value=(weight.to(torch.float8_e4m3fn), scale))
    monkeypatch.setattr(qf, "blockwise_cast_to_fp8_triton", cast)
    monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
    assert qf.resolve_fp8_block_quant_policy(None, config) == ((128, 128), None)
    assert qf.resolve_fp8_block_quant_policy(None, config | {"routed_experts_only": False}) is None
    for layer in range(40):
        mcore = f"module.module.language_model.decoder.layers.{layer}."
        hf = f"model.language_model.layers.{layer}."
        for fc, projections in (("linear_fc1", ("gate", "up")), ("linear_fc2", ("down",))):
            source = f"{mcore}mlp.experts.{fc}.weight7"
            inputs = [(f"{hf}mlp.experts.7.{proj}_proj.weight", weight) for proj in projections]
            exported = dict(qf.quantize_params_fp8(None, source, inputs, config))
            for name, _ in inputs:
                assert qf.should_fp8_quantize_param(source, name, config)
                assert exported[name].dtype == torch.float8_e4m3fn
                assert exported[name + "_scale_inv"] is scale
    assert cast.call_count == 120

    for module, hf_module in (
        ("mlp.shared_experts.linear_fc1", "mlp.shared_expert.gate_proj"),
        ("mlp.router", "mlp.gate"),
        ("self_attention.linear_qkv", "self_attn.q_proj"),
        ("self_attention.in_proj", "linear_attn.in_proj_qkv"),
        ("per_layer_embedding.ple_embedding.ngram_embedding", "ple.ple_embedding.ngram_embedding"),
    ):
        source = f"module.module.language_model.decoder.layers.0.{module}.weight"
        target = f"model.language_model.layers.0.{hf_module}.weight"
        assert not qf.should_fp8_quantize_param(source, target, config)
        assert dict(qf.quantize_params_fp8(None, source, [(target, weight)], config))[target] is weight


@pytest.mark.parametrize(
    "ignored",
    [
        "",
        "layers.0.mlp.experts",
        "layers.0.mlp.experts_foo",
        "model.language_model.layers.0.mlp.experts",
        "model.language_model.layers.0.mlp.experts_foo",
        "model.layers.0.mlp.experts",
        "model.layers.19.mlp.experts.7.up_proj",
        "mlp.experts",
        "experts",
        "layers.0.mlp",
        "layers.0",
        "mlp",
        "model",
        "language_model",
        "gate_proj",
        "up_proj",
        "up_proj.weight",
        "down_proj",
        "gate_up_proj",
        "w13",
        "w2",
    ],
)
def test_routed_fp8_rejects_ignored_experts(ignored):
    config = dict(
        quant_method="fp8",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        routed_experts_only=True,
        modules_to_not_convert=["mlp.gate", "mtp", ignored],
    )
    with pytest.raises(ValueError, match="modules_to_not_convert"):
        qf.resolve_fp8_block_quant_policy(None, config)
    with pytest.raises(ValueError, match="modules_to_not_convert"):
        qf.should_fp8_quantize_param(
            "decoder.layers.0.mlp.experts.linear_fc1.weight7",
            "model.language_model.layers.0.mlp.experts.7.gate_proj.weight",
            config,
        )


@pytest.mark.parametrize(
    ("ignored_layers", "modules", "conflict"),
    [
        (None, ["mlp.experts"], "modules_to_not_convert"),
        (["mtp"], ["mlp.experts"], "modules_to_not_convert"),
        (["mlp.experts"], ["mtp"], "ignored_layers"),
    ],
)
def test_routed_fp8_checks_both_ignore_lists(ignored_layers, modules, conflict):
    config = dict(
        quant_method="fp8",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        routed_experts_only=True,
        ignored_layers=ignored_layers,
        modules_to_not_convert=modules,
    )
    with pytest.raises(ValueError, match=conflict):
        qf.resolve_fp8_block_quant_policy(None, config)


def test_qwen_routed_fp8_rejects_requantization_and_packed_scales(monkeypatch):
    config = dict(
        quant_method="fp8", activation_scheme="dynamic", weight_block_size=[128, 128], routed_experts_only=True
    )
    source = "module.module.decoder.layers.0.mlp.experts.linear_fc1.to_wrap.weight0"
    target = "model.layers.0.mlp.experts.0.up_proj.weight"
    weight = torch.ones(128, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="modules_to_not_convert"):
        qf.should_fp8_quantize_param(source, target, config | {"modules_to_not_convert": ["up_proj.weight"]})
    with pytest.raises(ValueError, match="unquantized"):
        qf.quantize_params_fp8(None, source, [(target, weight.to(torch.float8_e4m3fn))], config)
    for override in ({"scale_fmt": "ue8m0"}, {"weight_block_size": [64, 128]}):
        assert qf.resolve_fp8_block_quant_policy(None, config | override) is None
        with pytest.raises(ValueError, match="continuous FP32"):
            qf.quantize_params_fp8(None, source, [(target, weight)], config | override)
    monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", lambda **_: True)
    packed = config | {"_sglang_receivers": [{"moe_runner_backend": "deep_gemm"}]}
    assert qf.resolve_fp8_block_quant_policy(None, packed) is None
    with pytest.raises(ValueError, match="packed UE8M0"):
        qf.quantize_params_fp8(None, source, [(target, weight)], packed)
