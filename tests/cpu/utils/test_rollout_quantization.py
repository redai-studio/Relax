# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import struct
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from packaging.version import Version

from relax.utils import quant_cast
from relax.utils.model_source import ModelSource
from relax.utils.quant_cast import resolve_receiver_quantization_config


@pytest.mark.parametrize(
    "extra,compatible",
    [
        ({"fmt": "e4m3", "weight_block_size": None, "scale_fmt": None, "modules_to_not_convert": []}, True),
        ({"weight_block_size": [128, 128]}, False),
        ({"scale_fmt": "ue8m0"}, False),
        ({"fmt": "e5m2"}, False),
    ],
)
def test_receiver_fp8_compares_effective_defaults(quantization_args, extra, compatible):
    first = {"quant_method": "fp8", "activation_scheme": "dynamic"}
    recipients = [
        ("first", quantization_args.hf_checkpoint, json.dumps({"quantization_config": first}), None),
        ("second", quantization_args.hf_checkpoint, json.dumps({"quantization_config": {**first, **extra}}), None),
    ]
    if compatible:
        assert resolve_receiver_quantization_config(quantization_args, SimpleNamespace(), recipients) == first
    else:
        with pytest.raises(ValueError, match="different quantization configs"):
            resolve_receiver_quantization_config(quantization_args, SimpleNamespace(), recipients)


@pytest.fixture
def compressed_checkpoint(tmp_path):
    pytest.importorskip("safetensors")
    checkpoint = tmp_path / "packed"
    checkpoint.mkdir()
    config = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "group",
                    "group_size": 128,
                    "symmetric": True,
                },
            }
        },
        "ignore": [],
    }
    (checkpoint / "config.json").write_text(json.dumps({"compression_config": config}))
    # A real, tiny safetensors file exercises the production header scan.
    header = json.dumps(
        {
            "vision_tower.proj.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.layers.0.mlp.experts.0.up_proj.weight_packed": {
                "dtype": "U8",
                "shape": [1],
                "data_offsets": [2, 3],
            },
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    (checkpoint / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0")
    return checkpoint, config


@pytest.mark.parametrize("alias", ["source", "original"])
def test_receiver_s3_alias_uses_local_metadata_and_shards(quantization_args, compressed_checkpoint, alias):
    path, _ = compressed_checkpoint
    args = quantization_args
    args.hf_checkpoint = str(path)
    args.model_source = ModelSource(uri="s3://test-bucket/model")
    args._model_source_original_hf_checkpoint = "s3://test-bucket/original"
    receiver = args.model_source.uri if alias == "source" else args._model_source_original_hf_checkpoint
    actual = resolve_receiver_quantization_config(args, SimpleNamespace(), [("policy", receiver, None, None)])
    assert actual["quant_method"] == "compressed-tensors"
    assert "re:.*vision_tower.*" in actual["ignore"]


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"quantization_config": None}, "compressed-tensors"),
        ({"quantization_config": None, "compression_config": None}, None),
        ({"quantization_config": {}}, None),
        ({"compression_config": {"quant_method": "other"}}, "other"),
    ],
)
def test_receiver_overrides_apply_before_compression_fallback(
    quantization_args, tmp_path, monkeypatch, overrides, expected
):
    path = tmp_path / "receiver_config"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"compression_config": {"quant_method": "compressed-tensors"}}))
    # This case tests metadata precedence; the separate packed-file case
    # exercises augmentation and shard discovery.
    monkeypatch.setattr(quant_cast, "augment_compressed_tensors_ignore", lambda config, _, **kwargs: config)
    actual = resolve_receiver_quantization_config(
        quantization_args, SimpleNamespace(), [("policy", str(path), json.dumps(overrides), None)]
    )
    assert actual == (None if expected is None else {"quant_method": expected})


@pytest.fixture
def quantization_args(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))
    return Namespace(
        hf_checkpoint=str(checkpoint),
        sglang_hf_checkpoint=None,
        sglang_dtype="auto",
        debug_train_only=False,
        fp16=False,
        sglang_json_model_override_args=None,
        sglang_config=None,
        sglang_quantization=None,
        rollout_num_gpus=2,
        rollout_num_gpus_per_engine=1,
        fully_async=False,
        hybrid=False,
    )


@pytest.mark.parametrize(
    "override,expected",
    [
        ({}, {"quant_method": "fp8"}),
        ({"quantization_config": None}, None),
        ({"quantization_config": {"quant_method": "other"}}, {"quant_method": "other"}),
    ],
)
def test_rollout_quantization_preserves_explicit_null(quantization_args, override, expected):
    args = quantization_args
    actual = resolve_receiver_quantization_config(
        args, SimpleNamespace(), [("receiver", args.hf_checkpoint, json.dumps(override), None)]
    )
    assert actual == expected


@pytest.mark.parametrize(
    "overrides,root_null,requested_quantization,keeps_fp8",
    [
        ({"text_config": {"use_cache": False}}, False, None, True),
        ({"text_config": {"quantization_config": None}}, False, None, True),
        ({"quantization_config": None, "text_config": {"quantization_config": None}}, False, None, False),
        ({"text_config": {"quantization_config": None}}, True, None, False),
        ({"quantization_config": None}, False, None, False),
        ({"text_config": {"use_cache": False}}, True, None, False),
        ({"text_config": {"use_cache": False}}, True, "fp8", True),
        ({"quantization_config": None}, False, "fp8", True),
    ],
)
def test_rollout_quantization_matches_receiver_text_config(
    quantization_args, overrides, root_null, requested_quantization, keeps_fp8
):
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader.weight_utils import get_quant_config
    from transformers import Qwen3VLConfig

    expected = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    path = Path(quantization_args.hf_checkpoint)
    config = Qwen3VLConfig(text_config={"quantization_config": expected})
    config.architectures = ["Qwen3VLForConditionalGeneration"]
    if root_null:
        config.quantization_config = None
    config.save_pretrained(path)
    receiver = ModelConfig(str(path), model_override_args=json.dumps(overrides), quantization=requested_quantization)
    if receiver.quantization is not None:
        loaded = get_quant_config(receiver, LoadConfig(load_format="dummy"), {})
        assert loaded.get_name() == "fp8"
        assert loaded.is_checkpoint_fp8_serialized
        assert loaded.weight_block_size == [128, 128]
    actual = resolve_receiver_quantization_config(
        quantization_args,
        SimpleNamespace(),
        [("receiver", str(path), json.dumps(overrides), requested_quantization)],
    )
    assert (actual["quant_method"] if actual else None) == receiver.quantization == ("fp8" if keeps_fp8 else None)
    if keeps_fp8:
        assert {k: v for k, v in actual.items() if not k.startswith("_")} == expected
    else:
        assert actual is None


def test_receiver_reuses_shard_headers_without_reusing_group_overrides(
    quantization_args, compressed_checkpoint, monkeypatch
):
    import safetensors

    path, config = compressed_checkpoint
    open_header = Mock(wraps=safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", open_header)
    recipients = [
        ("prefill", str(path), None, None),
        ("decode", str(path), json.dumps({"compression_config": {**config, "ignore": ["decode_only"]}}), None),
    ]
    with pytest.raises(ValueError, match="different quantization configs"):
        resolve_receiver_quantization_config(quantization_args, SimpleNamespace(), recipients)
    assert open_header.call_count == 1
    # A later resolution must read the checkpoint again, rather than retain a
    # process-global snapshot after new shards appear.
    from safetensors.torch import save_file

    save_file({"new_namespace.weight": torch.ones(1)}, path / "new.safetensors")
    actual = resolve_receiver_quantization_config(
        quantization_args, SimpleNamespace(), [("prefill", str(path), None, None)]
    )
    assert "re:.*new_namespace.*" in actual["ignore"]
    assert open_header.call_count == 3


@pytest.mark.parametrize("method", ["FP8", "modelopt_fp4"])
def test_receiver_mode_names_preserve_dense_block_fp8_layout(quantization_args, method):
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import Qwen3Config

    if method == "modelopt_fp4":
        from sglang.srt.utils import is_hip

        if is_hip():
            pytest.skip("modelopt_fp4 is not supported by SGLang on ROCm")
        if Version(version("sglang")) < Version("0.5.21"):
            pytest.skip("Loading serialized FP8 with modelopt_fp4 requires SGLang >= 0.5.21")
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.model_loader.weight_utils import get_quant_config

    expected = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    path = Path(quantization_args.hf_checkpoint)
    config = Qwen3Config(quantization_config=expected)
    config.architectures = ["Qwen3ForCausalLM"]
    config.save_pretrained(path)
    receiver = ModelConfig(str(path), quantization=method)
    loaded = get_quant_config(receiver, LoadConfig(load_format="dummy"), {})
    layer = LinearBase(128, 128, quant_config=loaded, prefix="model.layers.0.self_attn.q_proj")
    assert receiver.quantization == method.lower()
    assert isinstance(layer.quant_method, Fp8LinearMethod)
    assert layer.quant_method.is_checkpoint_fp8_serialized
    assert loaded.weight_block_size == [128, 128]
    actual = resolve_receiver_quantization_config(
        quantization_args, SimpleNamespace(), [("receiver", str(path), None, method)]
    )
    assert {k: v for k, v in actual.items() if not k.startswith("_")} == expected


@pytest.mark.parametrize(
    "config,fp16,group,packed",
    [
        ({"dtype": "bfloat16", "text_config": {"model_type": "qwen3_vl_text"}}, False, {}, True),
        ({"thinker_config": {"torch_dtype": "bfloat16", "text_config": {"hidden_size": 512}}}, False, {}, True),
        ({"dtype": "bfloat16", "text_config": {"torch_dtype": "float16"}}, False, {}, False),
        ({"dtype": "bfloat16"}, True, {}, False),
        ({"dtype": "bfloat16"}, True, {"dtype": "bfloat16"}, True),
    ],
)
def test_fp8_receiver_dtype_selects_scale_layout(quantization_args, monkeypatch, config, fp16, group, packed):
    from relax.backends.megatron.weight_conversion.processors import quantizer_fp8 as qf

    args = quantization_args
    args.fp16 = fp16
    args.sglang_fp8_gemm_runner_backend = "deep_gemm"
    quant = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    overrides = json.dumps({**config, "quantization_config": quant})
    resolved = resolve_receiver_quantization_config(
        args, None, [("policy", args.hf_checkpoint, overrides, None)], engine_overrides={"policy": group}
    )

    # Simulate Blackwell and the GPU kernels, keeping the actual sender dispatch.
    weight = torch.ones(128, 512, dtype=torch.bfloat16)
    blocks = torch.ones(1, 4)

    def requires_packing(*, output_dtype, **_):
        assert output_dtype == (torch.bfloat16 if packed else torch.float16)
        return output_dtype == torch.bfloat16

    monkeypatch.setattr(qf, "should_deepgemm_weight_requant_ue8m0", requires_packing)
    monkeypatch.setattr(qf, "blockwise_cast_to_fp8_triton", lambda *_: (weight, blocks))
    monkeypatch.setattr(qf, "quant_weight_ue8m0", lambda *_args, **_kw: (weight, blocks))
    monkeypatch.setattr(qf, "transform_scale_ue8m0", lambda scale, mn: torch.ones(mn, 1, dtype=torch.int32))
    name = "module.module.decoder.layers.0.self_attention.linear_proj.weight"
    converted = [("model.layers.0.self_attn.o_proj.weight", weight)]
    scale = qf.quantize_params_fp8(args, name, converted, resolved)[1][1]
    assert (scale.dtype, scale.shape) == ((torch.int32, (128, 1)) if packed else (torch.float32, (1, 4)))


@pytest.mark.parametrize("yaml_group,ue8m0", [(False, True), (True, True), (False, False)])
def test_elastic_fp8_receivers_must_agree_on_actual_scale_layout(quantization_args, monkeypatch, yaml_group, ue8m0):
    from relax.backends.megatron.weight_conversion.processors import quantizer_fp8 as qf

    args = quantization_args
    checkpoint = Path(args.hf_checkpoint)
    config = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    (checkpoint / "config.json").write_text(json.dumps({"quantization_config": config, "dtype": "bfloat16"}))
    args.sglang_fp8_gemm_runner_backend = "deep_gemm"
    dynamic_runner = "triton"
    if yaml_group:
        # The dynamic DeepGEMM receiver inherits the YAML group's BF16 output dtype.
        args.fp16 = True
        overrides = {"fp8_gemm_runner_backend": "triton", "dtype": "bfloat16"}
        group = {"worker_type": "regular", "num_gpus": 2, "overrides": overrides}
        path = checkpoint / "engines.yaml"
        path.write_text(json.dumps({"sglang": [{"name": "actor", "engine_groups": [group]}]}))
        args.sglang_config = str(path)
        dynamic_runner = "deep_gemm"
    args.rollout_elastic_config = {"engine_config": {"fp8_gemm_runner_backend": dynamic_runner}}
    resolved = quant_cast.resolve_push_quantization_config(args)

    weight = torch.ones(128, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(
        qf, "should_deepgemm_weight_requant_ue8m0", lambda output_dtype, **_: ue8m0 and output_dtype == torch.bfloat16
    )
    cast = Mock(return_value=[])
    monkeypatch.setattr(qf, "_quantize_param", cast)
    name = "module.module.decoder.layers.0.self_attention.linear_proj.weight"
    converted = [("model.layers.0.self_attn.o_proj.weight", weight)]
    if ue8m0:
        with pytest.raises(ValueError, match="different FP8 scale layouts"):
            qf.quantize_params_fp8(args, name, converted, resolved)
    else:
        qf.quantize_params_fp8(args, name, converted, resolved)
        assert cast.call_args.kwargs["pack_ue8m0"] is False
