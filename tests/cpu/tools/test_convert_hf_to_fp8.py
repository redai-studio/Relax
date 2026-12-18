# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the FP8 HF-checkpoint converter's fused-expert handling.

Qwen3.6 stores routed experts as a single fused 3-D tensor
(``...mlp.experts.gate_up_proj`` / ``.down_proj``). The converter must slice that
into per-expert 2-D projections, split ``gate_up`` into ``gate`` + ``up``, and
quantize each. It must also skip the vision tower and the shared-expert gate.

Most cases stub ``quant_fp8`` and safetensors I/O to isolate naming, slicing,
streaming, and indexing. Qwen mixed precision regressions use real CPU FP8
arithmetic and safetensors files to check values, scales, and preserved dtypes.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
import safetensors  # noqa: E402
import safetensors.torch  # noqa: E402

from relax.utils.quant_cast import fp8 as fp8_mod  # noqa: E402
from relax.utils.quant_cast import fp8_checkpoint as checkpoint_mod  # noqa: E402


_SOURCE = pathlib.Path(__file__).resolve().parents[3] / "scripts/tools/convert_hf_to_fp8.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("convert_hf_to_fp8_under_test", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()


class _FakeReader:
    """Minimal stand-in for a ``safetensors.safe_open`` handle."""

    def __init__(self, tensors):
        self._tensors = tensors

    def keys(self):
        return list(self._tensors.keys())

    def get_tensor(self, key):
        return self._tensors[key]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def harness(monkeypatch):
    """Patch heavy deps and run ``_process_file`` over an in-memory shard."""
    quant_shapes = []

    def _fake_quant_fp8(weight, strategy, block_size=None):
        quant_shapes.append(tuple(weight.shape))
        return weight.to(torch.float32), torch.ones(1, dtype=torch.float32)

    saved = {}

    def _fake_save_file(tensors, path, metadata=None):
        saved["tensors"] = dict(tensors)

    monkeypatch.setattr(fp8_mod, "quant_fp8", _fake_quant_fp8)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(safetensors.torch, "save_file", _fake_save_file)

    def _run(inputs, block_size=None):
        monkeypatch.setattr(safetensors, "safe_open", lambda *a, **k: _FakeReader(inputs))
        collector = checkpoint_mod.ConversionResult()
        mod._process_file(
            input_path="/in",
            output_path="/out",
            filename="model-00001-of-00001.safetensors",
            strategy="block" if block_size else "tensor",
            block_size=block_size,
            result_collector=collector,
        )
        return saved["tensors"], collector, quant_shapes

    return _run


class TestStoreQuantizedFp8:
    """Unit-level: scale-suffix selection follows the quantization strategy."""

    def test_per_tensor_scale_suffix(self, monkeypatch):
        monkeypatch.setattr(fp8_mod, "quant_fp8", lambda w, s, b=None: (w, torch.ones(1)))
        out = {}
        fp8_mod._store_quantized_fp8(out, "a.b", torch.zeros(2, 2), strategy="tensor", block_size=None)
        assert set(out) == {"a.b.weight", "a.b.weight_scale"}

    def test_block_scale_suffix(self, monkeypatch):
        monkeypatch.setattr(fp8_mod, "quant_fp8", lambda w, s, b=None: (w, torch.ones(1)))
        out = {}
        fp8_mod._store_quantized_fp8(out, "a.b", torch.zeros(2, 2), strategy="block", block_size=[128, 128])
        assert set(out) == {"a.b.weight", "a.b.weight_scale_inv"}

    def test_quantization_outputs_are_detached(self, monkeypatch):
        monkeypatch.setattr(
            fp8_mod,
            "quant_fp8",
            lambda weight, strategy, block_size=None: (weight * 2, weight.sum().view(1)),
        )
        weight = torch.ones(2, 2, requires_grad=True)
        qweight, scale = fp8_mod._quantize_on_device(weight, "tensor", None, "cpu")
        assert not qweight.requires_grad
        assert not scale.requires_grad


class TestFp8Options:
    def test_block_requires_two_positive_dimensions(self):
        with pytest.raises(ValueError, match="exactly two positive"):
            fp8_mod.validate_fp8_options("block", None)
        with pytest.raises(ValueError, match="exactly two positive"):
            fp8_mod.validate_fp8_options("block", [128, 0])

    def test_non_block_rejects_block_size(self):
        with pytest.raises(ValueError, match="only valid"):
            fp8_mod.validate_fp8_options("tensor", [128, 128])


class TestStreamingFp8Writer:
    @pytest.mark.parametrize(
        "packed_mtp,model_type", [(False, "qwen4_exp"), (True, "qwen4_exp"), (False, "qwen4_moe")]
    )
    def test_qwen38_export_requantizes_experts_and_preserves_other_modules(
        self, tmp_path: pathlib.Path, packed_mtp: bool, model_type: str
    ) -> None:
        """Use real FP8 arithmetic and safetensors; the generic mocked tests do
        not cover an FP8 source schema or Qwen's mixed precision boundary."""
        expert = "model.language_model.layers.0.mlp.experts.0.down_proj.weight"
        ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        weight = torch.empty(129, 130, dtype=torch.bfloat16)
        weight[:128, :128] = 224
        weight[:128, 128:] = 112
        weight[128:, :128] = 56
        weight[128:, 128:] = 28
        weight[0, 0] = 13.3125
        mtp = "mtp.layers.0.mlp.experts."
        mtp += "gate_up_proj" if packed_mtp else "0.gate_proj.weight"
        state = {
            expert: weight,
            ple + ".shard_0.weight": torch.full((9, 4), 0.703125, dtype=torch.bfloat16),
            "model.visual.blocks.0.mlp.linear_fc1.weight": torch.ones(4, 4, dtype=torch.bfloat16),
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.arange(16, dtype=torch.bfloat16)
            .reshape(4, 4)
            .t(),
            "model.language_model.layers.0.linear_attn.A_log": torch.tensor([1.0001], dtype=torch.float32),
            mtp: torch.ones((2, 8, 4) if packed_mtp else (4, 4), dtype=torch.bfloat16),
        }
        shared = [
            f"model.language_model.layers.0.mlp.shared_expert.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        for module in shared:
            shape = (128, 640) if module.endswith("down_proj") else (640, 128)
            state[module + ".weight"] = torch.ones(shape, dtype=torch.bfloat16)
        skipped = "model.language_model.layers.1.ple.key_proj.weight"
        source_keys = [*state, expert + "_scale_inv", ple + ".weight_scale", skipped]
        writer = checkpoint_mod.StreamingFP8Writer(
            dict.fromkeys(source_keys, "model.safetensors"),
            strategy="block",
            block_size=[128, 128],
            device="cpu",
            max_shard_size=32768,
            source_config={"model_type": model_type, "quantization_config": {"quant_method": "fp8"}},
        )
        saved = writer.save_generator(
            iter(state.items()),
            tmp_path,
            ignored_source_keys=(skipped,),
            ignored_source_key_prefixes=(ple + ".weight_scale",),
            ignored_source_key_suffixes=None,
        )
        index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
        assert saved == {*index["weight_map"].values(), "model.safetensors.index.json"}
        actual = {}
        for shard in set(index["weight_map"].values()):
            actual.update(safetensors.torch.load_file(tmp_path / shard))
        assert set(actual) == set(state) | {expert + "_scale_inv"}
        assert actual[expert].dtype == torch.float8_e4m3fn
        scale = actual[expert + "_scale_inv"]
        torch.testing.assert_close(scale, torch.tensor([[0.5, 0.25], [0.125, 0.0625]]), rtol=0, atol=0)
        restored = actual[expert].float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:129, :130]
        torch.testing.assert_close(restored, weight.float(), rtol=0.07, atol=0.01)
        for name, value in state.items():
            if name != expert:
                assert actual[name].dtype == value.dtype
                torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
        assert set(shared).issubset(writer.result.modules_to_not_convert)
        assert ple in writer.result.modules_to_not_convert
        assert "mtp" in writer.result.modules_to_not_convert
        assert index["metadata"]["total_size"] == sum(t.numel() * t.element_size() for t in actual.values())

    def test_bridge_ignored_keys_do_not_hide_missing_model_weights(self, tmp_path: pathlib.Path) -> None:
        writer = checkpoint_mod.StreamingFP8Writer(
            dict.fromkeys(["a.weight", "b.weight", "mtp.weight", "unused_scale_inv"], "model.safetensors"),
            strategy="tensor",
            block_size=None,
            device="cpu",
        )
        with pytest.raises(KeyError, match="did not yield 1 tensors"):
            writer.save_generator(
                iter([("a.weight", torch.ones(2, 2))]),
                tmp_path,
                ignored_source_key_prefixes=("mtp.",),
                ignored_source_key_suffixes=("_scale_inv",),
            )
        assert not (tmp_path / "model.safetensors.index.json").exists()

    @pytest.mark.parametrize("stale", ["scale", "payload"])
    def test_fp8_source_payloads_and_old_scales_are_not_reused(self, tmp_path: pathlib.Path, stale: str) -> None:
        writer = checkpoint_mod.StreamingFP8Writer(
            dict.fromkeys(["a.weight", "a.weight_scale_inv"], "model.safetensors"),
            strategy="block",
            block_size=[2, 2],
            device="cpu",
            source_config={"quantization_config": {"quant_method": "fp8"}},
        )
        name = "a.weight_scale_inv" if stale == "scale" else "a.weight"
        value = torch.ones(1) if stale == "scale" else torch.ones(2, 2).to(torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="dequantized|source scale"):
            writer.save_generator(iter([(name, value)]), tmp_path)
        assert not (tmp_path / "model.safetensors.index.json").exists()

    def test_quantizes_per_tensor_flushes_bounded_shards_and_rebuilds_index(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            fp8_mod,
            "quant_fp8",
            lambda weight, strategy, block_size=None: (weight.clone(), torch.ones(1, dtype=torch.float32)),
        )

        saved = []

        def _fake_save_file(tensors, path, metadata=None):
            saved.append((path.name, set(tensors), metadata))
            path.touch()

        monkeypatch.setattr(safetensors.torch, "save_file", _fake_save_file)

        writer = checkpoint_mod.StreamingFP8Writer(
            {
                "a.weight": "model-00001-of-00002.safetensors",
                "norm.weight": "model-00001-of-00002.safetensors",
                "b.weight": "model-00002-of-00002.safetensors",
            },
            strategy="block",
            block_size=[2, 2],
            device="cpu",
            max_shard_size=20,
        )
        writer.save_generator(
            iter(
                [
                    ("a.weight", torch.ones(2, 2)),
                    ("b.weight", torch.ones(2, 2)),
                    ("norm.weight", torch.ones(2, 2)),
                ]
            ),
            tmp_path,
        )

        assert len(saved) == 3
        assert saved[0][1] == {"a.weight", "a.weight_scale_inv"}
        assert saved[1][1] == {"b.weight", "b.weight_scale_inv"}
        assert saved[2][1] == {"norm.weight"}
        assert writer.result.modules_to_not_convert == ["norm"]

        with open(tmp_path / "model.safetensors.index.json") as f:
            index = json.load(f)
        assert index["weight_map"]["a.weight_scale_inv"] == "model-00001-of-00003.safetensors"
        assert index["weight_map"]["norm.weight"] == "model-00003-of-00003.safetensors"
        assert "norm.weight_scale_inv" not in index["weight_map"]
        assert index["metadata"]["total_size"] == 56
        assert len(list(tmp_path.glob("model-*-of-*.safetensors"))) == 3

    def test_strict_mode_rejects_incomplete_source_shard(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            fp8_mod,
            "quant_fp8",
            lambda weight, strategy, block_size=None: (weight.clone(), torch.ones(1, dtype=torch.float32)),
        )
        writer = checkpoint_mod.StreamingFP8Writer(
            {"a.weight": "model.safetensors", "b.weight": "model.safetensors"},
            strategy="tensor",
            block_size=None,
            device="cpu",
            max_shard_size=1,
        )
        existing_checkpoint = tmp_path / "model.safetensors"
        existing_checkpoint.write_bytes(b"existing checkpoint")
        with pytest.raises(KeyError, match="did not yield 1 tensors"):
            writer.save_generator(iter([("a.weight", torch.ones(2, 2))]), tmp_path, strict=True)
        assert existing_checkpoint.read_bytes() == b"existing checkpoint"
        assert not (tmp_path / "model.safetensors.index.json").exists()
        assert not list(tmp_path.glob(".fp8-export-*"))

    def test_keyboard_interrupt_during_commit_restores_existing_checkpoint(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            fp8_mod,
            "quant_fp8",
            lambda weight, strategy, block_size=None: (weight.clone(), torch.ones(1, dtype=torch.float32)),
        )
        monkeypatch.setattr(safetensors.torch, "save_file", lambda tensors, path, metadata=None: path.touch())

        existing_checkpoint = tmp_path / "model.safetensors"
        existing_checkpoint.write_bytes(b"existing checkpoint")
        original_replace = checkpoint_mod.os.replace

        def _interrupt_when_installing_shard(source, destination):
            if pathlib.Path(source).name.startswith(".fp8-shard-") and pathlib.Path(destination).parent == tmp_path:
                original_replace(source, destination)
                raise KeyboardInterrupt
            original_replace(source, destination)

        monkeypatch.setattr(checkpoint_mod.os, "replace", _interrupt_when_installing_shard)
        writer = checkpoint_mod.StreamingFP8Writer(
            {"a.weight": "model.safetensors"},
            strategy="tensor",
            block_size=None,
            device="cpu",
        )

        with pytest.raises(KeyboardInterrupt):
            writer.save_generator(iter([("a.weight", torch.ones(2, 2))]), tmp_path)

        assert existing_checkpoint.read_bytes() == b"existing checkpoint"
        assert not (tmp_path / "model.safetensors.index.json").exists()
        assert not list(tmp_path.glob(".fp8-export-*"))

    def test_config_uses_sorted_unique_ignored_modules(self):
        config = fp8_mod.build_quantization_config("block", [128, 128], ["z", "a", "z"])
        assert config["modules_to_not_convert"] == ["a", "z"]


class TestProcessFileFusedExperts:
    def test_fused_gate_up_and_down_are_split_per_expert(self, harness):
        inputs = {
            # 2 experts, gate_up rows = 2 * intermediate(=4), hidden = 3
            "L.mlp.experts.gate_up_proj": torch.randn(2, 8, 3),
            # 2 experts, intermediate = 4, hidden = 3
            "L.mlp.experts.down_proj": torch.randn(2, 3, 4),
        }
        saved, _collector, shapes = harness(inputs)

        expected = set()
        for i in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                expected.add(f"L.mlp.experts.{i}.{proj}.weight")
                expected.add(f"L.mlp.experts.{i}.{proj}.weight_scale")
        assert set(saved) == expected
        # gate_up (rows 8) is chunked into two (4, 3); down keeps (3, 4).
        assert shapes.count((4, 3)) == 4  # gate + up, 2 experts
        assert shapes.count((3, 4)) == 2  # down, 2 experts

    def test_regular_weight_quantized_and_excluded_modules_passthrough(self, harness):
        q = torch.randn(4, 4)
        visual = torch.randn(3, 3)
        gate = torch.randn(2, 2)
        inputs = {
            "L.self_attn.q_proj.weight": q,  # quantized (self_attn not excluded for FP8)
            "L.visual.blocks.0.attn.qkv.weight": visual,  # excluded: vision tower
            "L.mlp.shared_expert_gate.weight": gate,  # excluded: shared-expert gate
        }
        saved, collector, _shapes = harness(inputs)

        # q_proj is quantized -> weight + scale present
        assert "L.self_attn.q_proj.weight" in saved
        assert "L.self_attn.q_proj.weight_scale" in saved
        # excluded modules pass through untouched, no scale tensor emitted
        assert saved["L.visual.blocks.0.attn.qkv.weight"] is visual
        assert saved["L.mlp.shared_expert_gate.weight"] is gate
        assert "L.visual.blocks.0.attn.qkv.weight_scale" not in saved
        # and are recorded so downstream loaders skip them
        assert "L.visual.blocks.0.attn.qkv" in collector.modules_to_not_convert
        assert "L.mlp.shared_expert_gate" in collector.modules_to_not_convert

    def test_block_size_uses_inv_scale_for_fused_experts(self, harness):
        inputs = {"L.mlp.experts.down_proj": torch.randn(1, 3, 4)}
        saved, _collector, _shapes = harness(inputs, block_size=[128, 128])
        assert "L.mlp.experts.0.down_proj.weight" in saved
        assert "L.mlp.experts.0.down_proj.weight_scale_inv" in saved
