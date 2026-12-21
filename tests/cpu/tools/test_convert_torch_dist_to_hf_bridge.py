# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib.util
import io
import json
import sys
import weakref
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file


_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts/tools/convert_torch_dist_to_hf_bridge.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("convert_torch_dist_to_hf_bridge_under_test", _SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


converter = _load_module()


def _metadata(entries):
    return SimpleNamespace(state_dict_metadata={key: SimpleNamespace(size=size) for key, size in entries.items()})


def test_build_lora_checkpoint_spec_detects_dense_and_per_expert_adapters():
    metadata = _metadata(
        {
            "language_model.decoder.layers.0.in_proj.adapter.linear_in.weight": (32, 4096),
            "language_model.decoder.layers.0.in_proj.adapter.linear_out.weight": (8192, 32),
            "language_model.decoder.layers.0.mlp.experts.experts.linear_fc1.adapter.linear_in.weight": (
                512,
                32,
                4096,
            ),
            "language_model.decoder.layers.0.mlp.experts.experts.linear_fc1.adapter.linear_out.weight": (
                512,
                2048,
                32,
            ),
            "language_model.decoder.layers.0.weight": (4096, 4096),
        }
    )

    spec = converter._build_lora_checkpoint_spec(metadata)

    assert spec["rank"] == 32
    assert spec["share_expert_adapters"] is False
    assert spec["target_modules"] == [
        "language_model.decoder.layers.0.in_proj",
        "language_model.decoder.layers.0.mlp.experts.linear_fc1",
    ]
    assert len(spec["adapter_keys"]) == 4


def test_build_lora_checkpoint_spec_expands_collapsed_vision_layer_key():
    metadata = _metadata(
        {
            "vision_model.decoder.layers.self_attention.linear_qkv.adapter.linear_in.weight": (24, 32, 4096),
            "vision_model.decoder.layers.self_attention.linear_qkv.adapter.linear_out.weight": (24, 4096, 32),
            "vision_model.decoder.deepstack_merger_list.linear_fc1.adapter.linear_in.weight": (3, 32, 4096),
            "vision_model.decoder.deepstack_merger_list.linear_fc1.adapter.linear_out.weight": (3, 4096, 32),
            "language_model.decoder.layers.0.mlp.experts.experts.linear_fc1.adapter.linear_in.weight": (32, 4096),
            "language_model.decoder.layers.0.mlp.experts.experts.linear_fc1.adapter.linear_out.weight": (2048, 32),
            "vision_model.merger.linear_fc1.adapter.linear_in.weight": (32, 4096),
            "vision_model.merger.linear_fc1.adapter.linear_out.weight": (4096, 32),
        }
    )

    spec = converter._build_lora_checkpoint_spec(metadata)

    assert spec["target_modules"] == [
        "language_model.decoder.layers.0.mlp.experts.linear_fc1",
        "vision_model.decoder.deepstack_merger_list.*.linear_fc1",
        "vision_model.decoder.layers.*.self_attention.linear_qkv",
        "vision_model.merger.linear_fc1",
    ]
    assert spec["share_expert_adapters"] is True


def test_build_lora_checkpoint_spec_returns_none_for_full_checkpoint():
    assert converter._build_lora_checkpoint_spec(_metadata({"decoder.layers.0.weight": (4, 4)})) is None


def test_model_bridge_classifies_native_projection_and_nested_lora():
    projection = "encoder.adapter.proj.weight"
    prefix = "encoder.adapter.proj.adapter"
    nested = {f"{prefix}.linear_in.weight": (4, 16), f"{prefix}.linear_out.weight": (32, 4)}

    def is_adapter_param_name(key):
        return ".adapter." in key.removeprefix("encoder.adapter.")

    assert converter._build_lora_checkpoint_spec(_metadata({projection: (32, 16)}), is_adapter_param_name) is None
    weights = {projection: (32, 16), **nested}
    spec = converter._build_lora_checkpoint_spec(_metadata(weights), is_adapter_param_name)
    assert spec["adapter_keys"] == set(nested)
    chunk = SimpleNamespace(sharded_state_dict=lambda: {key: SimpleNamespace(key=key) for key in weights})
    paths = converter._adapter_checkpoint_paths([chunk], is_adapter_param_name)
    assert set(paths.values()) == set(nested)


def test_build_lora_checkpoint_spec_rejects_half_pair():
    metadata = _metadata({"decoder.layers.0.in_proj.adapter.linear_in.weight": (32, 4096)})
    with pytest.raises(ValueError, match="incomplete LoRA adapter pair"):
        converter._build_lora_checkpoint_spec(metadata)


@pytest.mark.parametrize("out_shape", [(3, 8, 2), (2, 8, 3)])
def test_build_lora_checkpoint_spec_rejects_incompatible_expert_factors(out_shape):
    prefix = "decoder.layers.0.mlp.experts.experts.linear_fc1.adapter."
    metadata = _metadata({prefix + "linear_in.weight": (2, 2, 4), prefix + "linear_out.weight": out_shape})
    with pytest.raises(ValueError, match="Incompatible LoRA factor shapes"):
        converter._build_lora_checkpoint_spec(metadata)


def test_optimizer_moments_are_excluded_from_adapter_reconstruction(tmp_path):
    import torch.distributed.checkpoint as dcp

    prefix = "decoder.layers.0.linear.adapter."
    adapters = {prefix + "linear_in.weight": torch.ones(2, 4), prefix + "linear_out.weight": torch.ones(4, 2)}
    moments = {"chained_0.optimizer.state.exp_avg." + key: torch.zeros_like(value) for key, value in adapters.items()}
    dcp.save({**adapters, **moments}, checkpoint_id=tmp_path, no_dist=True)
    spec = converter._build_lora_checkpoint_spec(converter._read_checkpoint_metadata(tmp_path))
    assert spec["adapter_keys"] == set(adapters)
    assert spec["target_modules"] == ["decoder.layers.0.linear"]


def test_lightweight_dcp_restores_adapters_and_preserves_frozen_weights(tmp_path, monkeypatch):
    pytest.importorskip("megatron.bridge.training.checkpointing")
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from megatron.bridge.training import model_load_save
    from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor

    from relax.backends.megatron.checkpoint import _hf_checkpoint_identity

    class Layer(torch.nn.Module):
        def sharded_state_dict(self):
            return {key: ShardedTensor.from_rank_offsets(key, value) for key, value in self.state_dict().items()}

    layer = Layer()
    layer.decoder = torch.nn.Module()
    attention = layer.decoder.self_attention = torch.nn.Module()
    attention.in_proj_split_names = ("query", "key", "value", "z", "beta", "alpha")
    attention.in_proj_split_sections = (2, 2, 4, 4, 2, 2)
    proj = attention.in_proj = torch.nn.Linear(2, 16, bias=False)
    frozen = torch.arange(32, dtype=torch.float32).view_as(proj.weight)
    a = torch.tensor([[2.0, 3.0]])
    # TP=2 stores each rank's six local sections together.
    stored_b = torch.tensor([0, 2, 4, 5, 8, 9, 12, 14, 1, 3, 6, 7, 10, 11, 13, 15]).float().view(-1, 1)
    base = str(tmp_path / "hf")
    metadata = {"format_version": 1, "base_hf_checkpoint": _hf_checkpoint_identity(base)}
    args = dict(lora_rank=1, lora_alpha=2, tensor_model_parallel_size=2)
    common = io.BytesIO()
    torch.save([{"args": SimpleNamespace(**args, relax_lora_checkpoint_metadata=metadata | args)}], common)
    common.seek(0)
    common_key = ShardedObject("common_state", None, (1,), (0,)).unique_key
    path = tmp_path / "checkpoint"
    hooks = []

    def wrap(chunks, training):
        proj.adapter = torch.nn.Module()
        proj.adapter.linear_in = torch.nn.Linear(2, 1, bias=False)
        proj.adapter.linear_out = torch.nn.Linear(1, 16, bias=False)
        return chunks

    def provide(**kwargs):
        chunks = [layer]
        for hook in hooks:
            chunks = hook(chunks)
        return chunks

    provider = SimpleNamespace(
        register_pre_wrap_hook=hooks.append,
        use_cpu_initialization=True,
        finalize=lambda: None,
        provide_distributed_model=provide,
    )
    bridge = SimpleNamespace(
        to_megatron_provider=lambda load_weights: provider,
        load_hf_weights=lambda chunks: proj.weight.copy_(frozen),
        save_hf_pretrained=lambda chunks, output, **kwargs: torch.save(chunks[0].state_dict(), output),
    )
    monkeypatch.setitem(sys.modules, "megatron.bridge.peft.utils", SimpleNamespace(create_peft=lambda cfg: wrap))
    monkeypatch.setattr(model_load_save, "temporary_distributed_context", lambda backend: nullcontext())
    prefix = "decoder.self_attention.in_proj.adapter."
    output = tmp_path / "export.pt"
    owned_group = not dist.is_initialized()
    if owned_group:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        dcp.save(
            {prefix + "linear_in.weight": a, prefix + "linear_out.weight": stored_b, common_key: common},
            checkpoint_id=path,
        )
        save_config(CheckpointingConfig("torch_dist", 1), str(path))
        spec = converter._build_lora_checkpoint_spec(converter._read_checkpoint_metadata(path))
        converter._export_checkpoint(bridge, str(path), output, strict=True, origin_hf_dir=base, lora_spec=spec)
    finally:
        if owned_group:
            dist.destroy_process_group()
    exported = torch.load(output, weights_only=True)
    torch.testing.assert_close(exported["decoder.self_attention.in_proj.weight"], frozen)
    torch.testing.assert_close(exported[prefix + "linear_in.weight"], a)
    torch.testing.assert_close(exported[prefix + "linear_out.weight"], torch.arange(16).float().view(-1, 1))


def test_assert_adapter_coverage_rejects_silent_adapter_drop():
    expected = {
        "decoder.layers.0.in_proj.adapter.linear_in.weight",
        "decoder.layers.0.in_proj.adapter.linear_out.weight",
    }
    with pytest.raises(ValueError, match="missing=1"):
        converter._assert_adapter_coverage(expected, {"decoder.layers.0.in_proj.adapter.linear_in.weight"})


def test_adapter_coverage_uses_persistent_sharded_tensor_key():
    persistent_key = "decoder.layers.0.mlp.experts.experts.linear_fc1.adapter.linear_in.weight"
    chunk = SimpleNamespace(
        sharded_state_dict=lambda: {
            "decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight": SimpleNamespace(key=persistent_key),
            "decoder.layers.0.mlp.experts.linear_fc1.to_wrap.weight": SimpleNamespace(key="ignored"),
        }
    )
    assert set(converter._adapter_checkpoint_paths([chunk]).values()) == {persistent_key}


@pytest.mark.parametrize("source_tp", [4, 1])
def test_checkpoint_load_restores_gdn_lora_rows_for_single_rank_export(monkeypatch, source_tp):
    # Give every row a unique value in the HF projection order.
    sizes = (4, 4, 12, 12, 4, 4)
    expected = torch.arange(sum(sizes) * 2, dtype=torch.float32).reshape(-1, 2)
    partitions = [section.chunk(source_tp) for section in expected.split(sizes)]
    stored = torch.cat([part for rank in zip(*partitions, strict=True) for part in rank])
    key = "language_model.decoder.layers.0.self_attention.in_proj"
    inputs = {f"{key}.adapter.linear_in.weight": (2, 3), f"{key}.adapter.linear_out.weight": stored.shape}
    fields = ("query", "key", "value", "z", "beta", "alpha")
    spec = converter._build_lora_checkpoint_spec(
        _metadata(inputs | {f"{key}.weight.{field}": (size, 3) for field, size in zip(fields, sizes, strict=True)})
    )
    # The model-local name can differ from the persistent DCP key.
    chunk = torch.nn.Module()
    chunk.proj = torch.nn.Module()
    chunk.proj.linear_in = torch.nn.Linear(3, 2, bias=False)
    chunk.proj.linear_out = torch.nn.Linear(2, sum(sizes), bias=False)
    chunk.sharded_state_dict = lambda: {
        name: SimpleNamespace(key=name.replace("proj.", f"{key}.adapter.")) for name in chunk.state_dict()
    }
    hooks = []
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.peft.utils",
        SimpleNamespace(create_peft=lambda cfg: lambda chunks, training: chunks),
    )
    args = SimpleNamespace(lora_rank=2, lora_alpha=4, tensor_model_parallel_size=source_tp)
    converter._register_lora_hook(SimpleNamespace(register_pre_wrap_hook=hooks.append), args, spec)
    hooks[0]([chunk])
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    def load(*args, **kwargs):
        chunk.load_state_dict({"proj.linear_in.weight": a, "proj.linear_out.weight": stored})
        # Bridge can retry with a state dict that aliases the live parameters.
        chunk.load_state_dict(chunk.state_dict())
        return [chunk]

    def save(chunks, *args, **kwargs):
        torch.testing.assert_close(chunks[0].proj.linear_out.weight, expected)
        torch.testing.assert_close(chunks[0].proj.linear_in.weight, a)

    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.training.model_load_save",
        SimpleNamespace(temporary_distributed_context=lambda backend: nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(unwrap_model=lambda chunks: chunks))
    bridge = SimpleNamespace(load_megatron_model=load, save_hf_pretrained=save)
    converter._export_checkpoint(bridge, "checkpoint", "output", strict=True, lora_spec=spec)


def test_checkpoint_precision_overrides_fp32_provider_default():
    provider = SimpleNamespace(bf16=False, fp16=False, params_dtype=torch.float32)
    converter._apply_checkpoint_precision(provider, SimpleNamespace(bf16=True, fp16=False))
    assert provider.bf16 is True
    assert provider.fp16 is False
    assert provider.params_dtype == torch.bfloat16
    converter._apply_checkpoint_precision(provider, SimpleNamespace(params_dtype=torch.float32))
    assert provider.bf16 is False
    assert provider.params_dtype == torch.float32


def test_export_dtype_cast_keeps_ple_shards_lazy_and_integer_buffers_intact():
    loaded = []
    live = []

    class Shards(Mapping):
        def __iter__(self):
            return iter(("shard_0", "shard_1", "offsets"))

        def __len__(self):
            return 3

        def __getitem__(self, name):
            assert not any(ref() is not None for ref in live)
            loaded.append(name)
            tensor = torch.arange(8, dtype=torch.int64 if name == "offsets" else torch.float32)
            live.append(weakref.ref(tensor))
            return tensor

    source = Shards()
    assert converter._cast_export_weight_dtype(source, None) is source
    converted = converter._cast_export_weight_dtype(source, torch.bfloat16)
    assert loaded == []
    for name, tensor in converted.items():
        assert tensor.dtype == (torch.int64 if name == "offsets" else torch.bfloat16)
        torch.testing.assert_close(tensor.float(), torch.arange(8, dtype=torch.float32))
        del tensor
    assert loaded == ["shard_0", "shard_1", "offsets"]


def test_bf16_writer_streams_out_of_order_views_and_filters_reference_keys(tmp_path, monkeypatch):
    import safetensors.torch

    from relax.utils.quant_cast.fp8_checkpoint import StreamingHFWriter

    save_file = safetensors.torch.save_file
    written = []

    def save_compact_shard(tensors, filename, metadata=None):
        sizes = [tensor.numel() * tensor.element_size() for tensor in tensors.values()]
        assert sum(sizes) <= 12
        for tensor, size in zip(tensors.values(), sizes):
            assert tensor.untyped_storage().nbytes() == size
            assert not tensor.requires_grad
        written.extend(tensors)
        save_file(tensors, filename, metadata=metadata)

    monkeypatch.setattr(safetensors.torch, "save_file", save_compact_shard)
    names = ["ple.shard_0", "layer.weight", "ple.shard_1"]
    expected = {name: torch.arange(6, dtype=torch.bfloat16).reshape(2, 3) + i for i, name in enumerate(names)}
    refs = []

    def tensors():
        for name in names:
            assert len(written) == len(refs)
            if len(refs) >= 2:
                # Once written, a slice must not keep the preceding full table alive.
                assert refs[-2]() is None
            backing = torch.zeros(100, 3, dtype=torch.bfloat16, requires_grad=True)
            with torch.no_grad():
                backing[:2].copy_(expected[name])
            refs.append(weakref.ref(backing))
            yield name, backing[:2]
            del backing

    source_map = {name: "original.safetensors" for name in [*names, "mtp.weight", "ple.shard_0_scale_inv"]}
    writer = StreamingHFWriter(source_map, max_shard_size=12)
    writer.save_generator(
        tensors(),
        tmp_path,
        ignored_source_key_prefixes=("mtp.",),
        ignored_source_key_suffixes=("_scale_inv",),
    )
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(names)
    assert index["metadata"]["total_size"] == 36
    assert len(set(index["weight_map"].values())) == 3
    for name, filename in index["weight_map"].items():
        torch.testing.assert_close(load_file(tmp_path / filename)[name], expected[name])
    assert all(ref() is None for ref in refs)


def test_bf16_writer_serializes_tied_storage_and_noncontiguous_tensors(tmp_path):
    from relax.utils.quant_cast.fp8_checkpoint import StreamingHFWriter

    weight = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    tensors = {"embedding": weight, "head": weight, "transposed": weight.T}
    writer = StreamingHFWriter(dict.fromkeys(tensors, "source.safetensors"), max_shard_size=1024)
    writer.save_generator(iter(tensors.items()), tmp_path)
    actual = load_file(tmp_path / "model.safetensors")
    for name, expected in tensors.items():
        torch.testing.assert_close(actual[name], expected)


def test_bf16_writer_rejects_missing_backbone_without_replacing_output(tmp_path):
    from relax.utils.quant_cast.fp8_checkpoint import StreamingHFWriter

    existing = tmp_path / "model.safetensors"
    existing.write_bytes(b"previous export")
    writer = StreamingHFWriter({"a": "source.safetensors", "b": "source.safetensors"}, max_shard_size=8)
    with pytest.raises(KeyError, match="did not yield 1 tensors"):
        writer.save_generator(iter([("a", torch.ones(4, dtype=torch.bfloat16))]), tmp_path)
    assert existing.read_bytes() == b"previous export"
    assert not (tmp_path / "model.safetensors.index.json").exists()


def test_export_checkpoint_loads_on_cpu_and_merges_without_autograd(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.training.model_load_save",
        SimpleNamespace(temporary_distributed_context=lambda backend: nullcontext()),
    )
    weight = torch.nn.Parameter(torch.ones(2, 2))
    saved = []

    class Bridge:
        def load_megatron_model(self, path, **kwargs):
            assert kwargs["use_cpu_initialization"] is True
            return weight

        def save_hf_pretrained(self, model, path, **kwargs):
            assert kwargs["merge_adapter_weights"] is True
            assert kwargs["weight_dtype"] == torch.bfloat16
            merged = model + model @ model
            assert not merged.requires_grad
            saved.append(merged)

    converter._export_checkpoint(Bridge(), "checkpoint", tmp_path, strict=True, weight_dtype=torch.bfloat16)
    torch.testing.assert_close(saved[0], torch.full((2, 2), 3.0))
