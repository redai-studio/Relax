# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU coverage of PEFT and native DeepSeek V4.1 LoRA checkpoint merges."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import sys
from argparse import Namespace

import pytest


torch = pytest.importorskip("torch")

_SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[3] / "scripts/tools/merge_lora_adapter_to_hf.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("merge_lora_adapter_to_hf_under_test", _SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


merge_lora = _load_module()


class _FakeAdapterFile:
    """Stands in for a ``safe_open`` handle."""

    def __init__(self, tensors):
        self._tensors = tensors

    def get_tensor(self, key):
        return self._tensors[key]


class TestPairAdapterKeys:
    def test_pairs_and_strips_the_peft_prefix(self):
        """Keys are grouped by the base tensor they adapt, sans
        ``base_model.model.``."""
        pairs = merge_lora._pair_adapter_keys(
            [
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "model.layers.0.mlp.experts.gate_up_proj.lora_A.default.weight",
                "model.layers.0.mlp.experts.gate_up_proj.lora_B.default.weight",
            ]
        )
        assert set(pairs) == {
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
        }
        assert pairs["model.layers.0.self_attn.q_proj"]["B"].endswith("lora_B.weight")

    def test_unrecognized_tensor_is_a_hard_error(self):
        """Silently dropping an unknown tensor would produce a wrongly-merged
        model."""
        with pytest.raises(ValueError, match="neither lora_A nor lora_B"):
            merge_lora._pair_adapter_keys(["model.layers.0.self_attn.q_proj.lora_embedding_A"])

    def test_half_pair_is_a_hard_error(self):
        with pytest.raises(ValueError, match="missing their A or B half"):
            merge_lora._pair_adapter_keys(["model.layers.0.self_attn.q_proj.lora_A.weight"])


class TestResolveBaseKeys:
    def test_resolves_linear_weights_and_grouped_expert_params(self):
        """``nn.Linear`` adds ``.weight``; a 3-D grouped expert parameter does
        not."""
        pairs = {"model.layers.0.self_attn.q_proj": {}, "model.layers.0.mlp.experts.gate_up_proj": {}}
        base_keys = {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.experts.gate_up_proj"}
        assert merge_lora._resolve_base_keys(pairs, base_keys) == {
            "model.layers.0.self_attn.q_proj": "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.experts.gate_up_proj": "model.layers.0.mlp.experts.gate_up_proj",
        }

    def test_unmatched_pair_is_a_hard_error(self):
        """Usually means ``--base-hf-dir`` is not the base the adapter was
        trained on."""
        with pytest.raises(ValueError, match="no matching tensor in the base model"):
            merge_lora._resolve_base_keys({"model.layers.0.self_attn.q_proj": {}}, {"model.embed_tokens.weight"})


@pytest.mark.parametrize("dry_run", [False, True])
def test_merge_rejects_scaled_fp8_target_before_writing(tmp_path, monkeypatch, dry_run):
    from safetensors.torch import save_file

    key = "model.language_model.layers.0.mlp.experts.down_proj"
    base, adapter, output = (tmp_path / name for name in ("base", "adapter", "merged"))
    base.mkdir()
    adapter.mkdir()
    save_file(
        {key: torch.ones(2, 2).to(torch.float8_e4m3fn), key + "_scale_inv": torch.tensor([2.0])},
        base / "model.safetensors",
    )
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1}))
    save_file(
        {key + ".lora_A.weight": torch.ones(1, 2), key + ".lora_B.weight": torch.ones(2, 1)},
        adapter / "adapter_model.safetensors",
    )
    argv = ["merge", "--base-hf-dir", str(base), "--adapter-dir", str(adapter), "--output-dir", str(output)]
    monkeypatch.setattr(sys, "argv", argv + (["--dry-run"] if dry_run else []))
    with pytest.raises(ValueError, match="unquantized"):
        merge_lora.main()
    assert not output.exists()


class TestMergeShard:
    def test_merges_a_2d_linear_weight_with_scaling(self):
        lora_a = torch.randn(2, 4)
        lora_b = torch.randn(3, 2)
        base = torch.randn(3, 4, dtype=torch.bfloat16)
        shard = {"w.weight": base.clone()}

        merged = merge_lora._merge_shard(
            shard,
            {"w": "w.weight"},
            _FakeAdapterFile({"a": lora_a, "b": lora_b}),
            {"w": {"A": "a", "B": "b"}},
            scaling=2.0,
            device="cpu",
        )

        expected = (base.float() + 2.0 * (lora_b @ lora_a)).to(torch.bfloat16)
        assert merged == ["w.weight"]
        assert shard["w.weight"].dtype == torch.bfloat16
        assert torch.equal(shard["w.weight"], expected)

    def test_merges_grouped_experts_as_a_batched_matmul(self):
        """A 3-D expert parameter folds per-expert, not as one flat matmul."""
        num_experts = 3
        lora_a = torch.randn(num_experts, 2, 4)
        lora_b = torch.randn(num_experts, 5, 2)
        base = torch.zeros(num_experts, 5, 4)
        shard = {"experts.gate_up_proj": base.clone()}

        merge_lora._merge_shard(
            shard,
            {"experts.gate_up_proj": "experts.gate_up_proj"},
            _FakeAdapterFile({"a": lora_a, "b": lora_b}),
            {"experts.gate_up_proj": {"A": "a", "B": "b"}},
            scaling=0.5,
            device="cpu",
        )

        for e in range(num_experts):
            assert torch.allclose(shard["experts.gate_up_proj"][e], 0.5 * (lora_b[e] @ lora_a[e]), atol=1e-6)

    def test_shape_mismatch_is_a_hard_error(self):
        """Catches an adapter exported against a differently-shaped base."""
        shard = {"w.weight": torch.zeros(7, 4)}
        with pytest.raises(ValueError, match="does not match base tensor"):
            merge_lora._merge_shard(
                shard,
                {"w": "w.weight"},
                _FakeAdapterFile({"a": torch.zeros(2, 4), "b": torch.zeros(3, 2)}),
                {"w": {"A": "a", "B": "b"}},
                scaling=1.0,
                device="cpu",
            )


class TestReadAdapterScaling:
    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({"r": 16, "lora_alpha": 32}, 2.0),
            ({"r": 16, "lora_alpha": 32, "use_rslora": True}, 8.0),  # alpha / sqrt(r)
        ],
    )
    def test_scaling_rule(self, tmp_path, config, expected):
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        assert merge_lora._read_adapter_scaling(tmp_path) == pytest.approx(expected)

    def test_missing_rank_or_alpha_is_a_hard_error(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 16}))
        with pytest.raises(ValueError, match="missing 'r' / 'lora_alpha'"):
            merge_lora._read_adapter_scaling(tmp_path)


@pytest.fixture
def v41_lora_checkpoint(tmp_path, request):
    from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import save

    from relax.backends.megatron.checkpoint import _hf_checkpoint_identity
    from relax.utils.model_assets import load_model_assets

    base = tmp_path / "base"
    base.mkdir()
    assets = load_model_assets("deepseekv41")
    variant = getattr(request, "param", None)
    pp_size = 2 if variant in ("language", "missing_adapter_pair") else 1
    config = {
        "model_type": "deepseek_v41",
        "image_token_id": 1,
        "text_config": {
            "hidden_size": 1,
            "vocab_size": 4,
            "num_hidden_layers": pp_size,
            "n_routed_experts": 2,
            "engram_layer_ids": [0],
        },
        "vision_config": {
            "hidden_size": 1,
            "intermediate_size": 1,
            "patch_size": 1,
            "downsample_ratio": 1,
            "num_hidden_layers": 1,
        },
    }
    (base / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (base / name).write_text("{}")
    for name in assets.NATIVE_VISION_FILES:
        (base / name).parent.mkdir(exist_ok=True)
        (base / name).write_text(f"# {name}\n")

    # 1 + 3 * (65/64) * (35/32) = 8873/2048, which rounds once to BF16 as 4.34375.
    merged_values = {
        "attn.wq_a": 4.34375,
        "ffn.shared_experts.w1": 19,
        "ffn.shared_experts.w2": 64,
        "ffn.shared_experts.w3": 31,
        "ffn.experts.0.w1": 16,
        "ffn.experts.0.w2": 82,
        "ffn.experts.0.w3": 19,
        "ffn.experts.1.w1": 43,
        "ffn.experts.1.w2": 121,
        "ffn.experts.1.w3": 49,
    }
    merged_values = {
        f"layers.{layer}.{name}.weight": value for layer in range(pp_size) for name, value in merged_values.items()
    }
    language = {name: torch.ones(1, 1, dtype=torch.bfloat16) for name in merged_values}
    for layer in range(pp_size):
        language[f"layers.{layer}.attn.wo_b.weight"] = torch.ones(1, 1, dtype=torch.bfloat16)
    language["layers.0.engram.embed.weight"] = torch.tensor([127, 255], dtype=torch.uint8)
    language["layers.0.engram.embed.scale"] = torch.tensor([0, 128], dtype=torch.uint8)
    vision = {
        name: torch.full(shape, value, dtype=torch.bfloat16)
        for value, (name, shape) in enumerate(assets.vision_tensor_shapes(config).items(), start=1)
    }
    weight_map = {}
    for filename, tensors in (("language.safetensors", language), ("vision.safetensors", vision)):
        save_file(tensors, base / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    factors = {
        "self_attention.linear_q_down_proj": ([[1.015625]], [[1.09375]]),
        "mlp.shared_experts.linear_fc1": ([[2]], [[3], [5]]),
        "mlp.shared_experts.linear_fc2": ([[3]], [[7]]),
        "mlp.experts.experts.linear_fc1": ([[[1]], [[2]]], [[[5], [6]], [[7], [8]]]),
        "mlp.experts.experts.linear_fc2": ([[[3]], [[4]]], [[[9]], [[10]]]),
    }
    scope = "language"
    targets = ("linear_q_down_proj", "linear_fc1", "linear_fc2")
    if variant in ("all", "language"):
        scope = variant
        targets = ("linear_qkv", "linear_proj")
        factors = {"self_attention.linear_proj": ([[2]], [[3]])}
        merged_values = {f"layers.{layer}.attn.wo_b.weight": 19 for layer in range(pp_size)}
    elif variant == "unsupported_adapter":
        factors["self_attention.linear_qkv"] = ([[2]], [[3]])
    elif variant == "empty_adapter":
        factors = {}
    elif variant == "wrong_rank":
        factors["self_attention.linear_proj"] = ([[2], [4]], [[3, 5]])
    state = {"optimizer": torch.zeros(1)}
    trainable_names = []
    for module, pair in factors.items():
        for side, value in zip(("in", "out"), pair, strict=True):
            local_module = module.replace("mlp.experts.experts.", "mlp.experts.")
            trainable_names.append(f"decoder.layers.0.{local_module}.adapter.linear_{side}.weight")
            for layer in range(pp_size):
                state[f"decoder.layers.{layer}.{module}.adapter.linear_{side}.weight"] = torch.tensor(
                    value, dtype=torch.bfloat16
                )
    if variant == "missing_expert_factor":
        del state["decoder.layers.0.mlp.experts.experts.linear_fc2.adapter.linear_out.weight"]
    elif variant == "missing_adapter_pair":
        for side in ("in", "out"):
            del state[f"decoder.layers.1.mlp.shared_experts.linear_fc2.adapter.linear_{side}.weight"]
    elif variant == "extra_model_weight":
        state["v41_frozen_vision.projector.weight"] = torch.ones(1, dtype=torch.bfloat16)
    iteration = tmp_path / "iter_0000007"
    save(state, checkpoint_id=iteration, no_dist=True)
    contract = {
        "format_version": 1,
        "base_hf_checkpoint": _hf_checkpoint_identity(str(base)),
        "lora_scope": scope,
        "lora_target_modules": targets,
        "lora_rank": 1,
        "lora_alpha": 3,
        "pipeline_model_parallel_size": pp_size,
        "trainable_parameter_names": tuple(trainable_names),
    }
    args = Namespace(save_lora_only=True, relax_lora_checkpoint_metadata=contract)
    torch.save({"args": args, "iteration": 7, "opt_param_scheduler": {}, "rng_state": []}, iteration / "common.pt")
    save_config(CheckpointingConfig(sharded_backend="torch_dist"), str(iteration))
    assets.check_frozen_base(iteration, base, record=True)
    return base, iteration, merged_values


def _run_native_merge(monkeypatch, base, iteration, output, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_SCRIPT_PATH),
            "--base-hf-dir",
            str(base),
            "--adapter-dir",
            str(iteration),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            *extra,
        ],
    )
    merge_lora.main()


@pytest.mark.parametrize("v41_lora_checkpoint", [None, "all", "language"], indirect=True)
def test_native_v41_lora_merges_language_and_preserves_composite_assets(tmp_path, monkeypatch, v41_lora_checkpoint):
    from safetensors.torch import load_file

    base, iteration, expected = v41_lora_checkpoint
    output = tmp_path / "merged"
    _run_native_merge(monkeypatch, base, iteration, output, "--dry-run")
    assert not output.exists()
    _run_native_merge(monkeypatch, base, iteration, output)

    for source in base.rglob("*"):
        if source.suffix in {".py", ".json"} and source.name != "model.safetensors.index.json":
            assert (output / source.relative_to(base)).read_bytes() == source.read_bytes()

    def read_weights(root):
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {filename: load_file(root / filename) for filename in set(index.values())}
        return {name: shards[filename][name] for name, filename in index.items()}

    original, merged = read_weights(base), read_weights(output)
    assert merged.keys() == original.keys()
    for name, tensor in original.items():
        assert merged[name].dtype == tensor.dtype
        if name in expected:
            assert torch.equal(tensor, torch.ones_like(tensor)), name
            tensor = torch.full_like(tensor, expected[name])
        assert torch.equal(merged[name], tensor), name


def test_native_v41_lora_rejects_changed_vision_asset(tmp_path, monkeypatch, v41_lora_checkpoint):
    base, iteration, _ = v41_lora_checkpoint
    other_base = shutil.copytree(base, tmp_path / "other-base")
    (other_base / "inference/vision.py").write_text("# a different visual encoder\n")
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="(?i)base|identity"):
        _run_native_merge(monkeypatch, other_base, iteration, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("v41_lora_checkpoint", "error"),
    [
        ("missing_expert_factor", "Incomplete LoRA pair"),
        ("missing_adapter_pair", r"Missing trained LoRA.*decoder\.layers\.1\.mlp\.shared_experts\.linear_fc2"),
        ("unsupported_adapter", "linear_qkv"),
        ("extra_model_weight", "v41_frozen_vision"),
        ("empty_adapter", "No LoRA adapter"),
        ("wrong_rank", "Invalid LoRA shapes"),
    ],
    indirect=["v41_lora_checkpoint"],
)
def test_native_v41_lora_rejects_invalid_saved_weights(tmp_path, monkeypatch, v41_lora_checkpoint, error):
    base, iteration, _ = v41_lora_checkpoint
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match=error):
        _run_native_merge(monkeypatch, base, iteration, output)
    assert not output.exists()
