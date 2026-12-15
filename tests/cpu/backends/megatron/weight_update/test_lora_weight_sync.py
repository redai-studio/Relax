# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the LoRA weight-sync path (adapter mode, colocate sync, fully-
async).

Consolidates three previously separate suites:

- **Adapter mode** — delta extraction/sparse filtering (``extract_lora_delta``),
  the mode predicates that gate adapter vs merge paths, and the checkpoint save
  that writes an HF-PEFT dir + adapter-mode metadata.
- **Colocate sync** — the transport-independent ``LoraAdapterSync`` helper:
  ``config_dict`` (HF-PEFT shape + Megatron->SGLang target-module conversion).
- **Fully-async** — the pure/logic pieces gating the DeviceDirectBackend path:
  the adapter-param skip predicate, the delta-skip early-return contract, the
  Megatron->HF target-module expansion, the tp_size=1 merge formula, and the
  base/adapter prefix-join used by the merge lookup.
"""

import ast
import json
import re
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from relax.utils.megatron_peft_utils import (
    convert_megatron_to_hf_target_modules,
    extract_lora_delta,
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
)


# ---------------------------------------------------------------------------
# Adapter mode: delta extraction, mode predicates, checkpoint metadata
# ---------------------------------------------------------------------------


class TestLoRADeltaExtraction:
    """Test LoRA delta extraction and sparse filtering."""

    def test_extract_lora_delta_first_sync(self):
        """First sync (old_state=None) returns the complete LoRA state."""
        new_state = {
            "lora_a": torch.randn(32, 128),
            "lora_b": torch.randn(128, 32),
        }

        delta, new_saved = extract_lora_delta(new_state, old_lora_state=None)

        assert len(delta) == 2
        assert torch.allclose(delta["lora_a"], new_state["lora_a"])
        assert torch.allclose(delta["lora_b"], new_state["lora_b"])
        # Saved state is decoupled from the returned delta for the next comparison.
        assert torch.allclose(new_saved["lora_a"], new_state["lora_a"])

    def test_extract_lora_delta_sparse_filtering(self):
        """Changes below the threshold are filtered out (delta-skip)."""
        state1 = {
            "lora_a": torch.ones(10, 10),
            "lora_b": torch.ones(10, 10) * 2.0,
        }
        state2 = {
            "lora_a": torch.ones(10, 10) + 1e-8,  # tiny change
            "lora_b": torch.ones(10, 10) * 2.0,
        }

        delta, _ = extract_lora_delta(state2, old_lora_state=state1, threshold=1e-6)

        assert len(delta) == 0

    def test_extract_lora_delta_significant_changes(self):
        """Significant changes are captured as (new - old)."""
        state1 = {
            "lora_a": torch.ones(10, 10),
            "lora_b": torch.ones(10, 10) * 2.0,
        }
        state2 = {
            "lora_a": torch.ones(10, 10) + 0.1,
            "lora_b": torch.ones(10, 10) * 2.0,
        }

        delta, _ = extract_lora_delta(state2, old_lora_state=state1)

        assert "lora_a" in delta
        assert "lora_b" not in delta
        assert torch.allclose(delta["lora_a"], torch.ones(10, 10) * 0.1, atol=1e-7)

    def test_extract_lora_delta_new_parameters(self):
        """A parameter absent from old_state is included in full."""
        state1 = {"lora_a": torch.ones(10, 10)}
        state2 = {
            "lora_a": torch.ones(10, 10),
            "lora_b": torch.randn(10, 10),
        }

        delta, _ = extract_lora_delta(state2, old_lora_state=state1)

        assert "lora_b" in delta
        assert torch.allclose(delta["lora_b"], state2["lora_b"])


class TestModePredicates:
    """Test the LoRA mode predicates used to gate adapter vs merge paths."""

    def test_is_lora_adapter_mode_flag(self):
        args_adapter = MagicMock()
        args_adapter.lora_adapter_mode = True
        args_merge = MagicMock()
        args_merge.lora_adapter_mode = False

        assert is_lora_adapter_mode(args_adapter)
        assert not is_lora_adapter_mode(args_merge)

    def test_missing_attrs_default_false(self):
        # Plain object without the LoRA attributes -> predicates must not raise.
        class Empty:
            pass

        empty = Empty()
        assert not is_lora_adapter_mode(empty)
        assert not is_lora_merge_mode(empty)
        assert not is_lora_enabled(empty)


class TestCheckpointModeDetection:
    """Test checkpoint save gathers the adapter and records adapter-mode
    metadata."""

    def test_checkpoint_save_with_metadata(self):
        # checkpoint.py imports megatron.training at module load; skip when unavailable (CPU-only CI).
        pytest.importorskip("megatron.training.checkpointing")

        from relax.backends.megatron.checkpoint import _save_lora_to_checkpoint

        Item = namedtuple("Item", ["param_name", "weight"])

        with tempfile.TemporaryDirectory() as tmpdir:
            model = MagicMock()

            args = MagicMock()
            args.lora_rank = 32
            args.lora_alpha = 32
            args.lora_target_modules = ["linear_qkv", "linear_proj"]
            args.lora_dropout = 0.1
            args.lora_merge_mode = False
            args.lora_adapter_mode = True

            bridge = MagicMock()
            bridge.export_adapter_weights.return_value = [
                Item("base_model.model.layers.0.self_attn.q_proj.lora_A.weight", torch.randn(32, 16)),
                Item("base_model.model.layers.0.self_attn.q_proj.lora_B.weight", torch.randn(16, 32)),
            ]

            def fake_gather(obj, object_gather_list=None, dst=0, group=None):
                if object_gather_list is not None:
                    object_gather_list[0] = obj

            def fake_all_gather(output, obj, group=None):
                output[0] = obj

            with (
                patch("torch.distributed.get_rank", return_value=0),
                patch("torch.distributed.get_world_size", return_value=1),
                patch("torch.distributed.all_gather_object", side_effect=fake_all_gather),
                patch("torch.distributed.gather_object", side_effect=fake_gather),
                patch("torch.distributed.broadcast_object_list"),
                patch("relax.backends.megatron.checkpoint.get_gloo_group", return_value=None),
                patch("relax.backends.megatron.checkpoint.megatron_bridge_utils.patch_megatron_model"),
            ):
                _save_lora_to_checkpoint(model, tmpdir, args, bridge=bridge)

            adapter_dir = Path(tmpdir) / "lora_adapter"
            assert (adapter_dir / "adapter_config.json").exists()
            assert (adapter_dir / "adapter_model.safetensors").exists()

            meta = json.loads((adapter_dir / "relax_lora_meta.json").read_text())
            assert meta["lora_adapter_mode"] is True
            assert meta["lora_merge_mode"] is False

    def test_empty_adapter_export_is_a_hard_error(self):
        pytest.importorskip("megatron")

        from relax.backends.megatron.checkpoint import _save_lora_to_checkpoint

        args = MagicMock(
            lora_rank=32,
            lora_alpha=32,
            lora_target_modules=["linear_qkv"],
            lora_dropout=0.0,
            lora_merge_mode=False,
            lora_adapter_mode=False,
        )
        bridge = MagicMock()
        bridge.export_adapter_weights.return_value = []

        def fake_all_gather(output, obj, group=None):
            output[0] = obj

        def fake_gather(obj, object_gather_list=None, dst=0, group=None):
            object_gather_list[0] = obj

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=1),
            patch("torch.distributed.all_gather_object", side_effect=fake_all_gather),
            patch("torch.distributed.gather_object", side_effect=fake_gather),
            patch("torch.distributed.broadcast_object_list"),
            patch("relax.backends.megatron.checkpoint.get_gloo_group", return_value=None),
            patch("relax.backends.megatron.checkpoint.megatron_bridge_utils.patch_megatron_model"),
            pytest.raises(RuntimeError, match="no adapter parameters"),
        ):
            _save_lora_to_checkpoint(MagicMock(), tmpdir, args, bridge=bridge)


# ---------------------------------------------------------------------------
# Colocate sync: the transport-independent LoraAdapterSync helper
# ---------------------------------------------------------------------------


def _make_sync(tmp_path, model_type="qwen3", save="/data/run"):
    # The helper imports relax.backends.megatron.misc_utils; skip if unavailable.
    lora_adapter_sync = pytest.importorskip("relax.backends.megatron.weight_update.lora_adapter_sync")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    args = SimpleNamespace(
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_target_modules=["linear_qkv", "linear_proj"],
        save=save,
        hf_checkpoint=str(tmp_path),
    )
    return lora_adapter_sync.LoraAdapterSync(args, model=None)


class TestConfigDict:
    def test_config_dict_shape(self, tmp_path):
        cd = _make_sync(tmp_path).config_dict()
        assert cd["r"] == 8
        assert cd["lora_alpha"] == 16
        assert cd["lora_dropout"] == 0.05
        assert cd["peft_type"] == "LORA"
        assert cd["task_type"] == "CAUSAL_LM"
        assert cd["bias"] == "none"

    def test_config_dict_converts_target_modules_to_engine_flavor(self, tmp_path):
        # Canonical Megatron names must be expanded to the leaf names SGLang matches by.
        cd = _make_sync(tmp_path).config_dict()
        assert "linear_qkv" not in cd["target_modules"]
        assert {"q_proj", "k_proj", "v_proj", "o_proj"}.issubset(set(cd["target_modules"]))

    def test_native_qwen4_config_preserves_gdn_gate_targets(self, tmp_path):
        sync = _make_sync(tmp_path, model_type="qwen4_moe")
        sync.args.lora_target_modules = ["in_proj"]
        assert sync.config_dict()["target_modules"] == ["in_proj_qkvz", "in_proj_ba"]


class TestInitialState:
    def test_fresh_sync_state(self, tmp_path):
        h = _make_sync(tmp_path)
        assert h.base_sync_done is False
        assert h.adapter_loaded is False
        assert h.prev_state is None
        assert h.bridge is None


# ---------------------------------------------------------------------------
# Fully-async: DeviceDirectBackend logic gates
# ---------------------------------------------------------------------------


class TestAdapterSkipPredicate:
    """`is_lora_adapter_param` decides what the rollout convert loop skips."""

    def test_megatron_bridge_adapter_names_matched(self):
        assert is_lora_adapter_param("decoder.layers.0.self_attention.linear_qkv.adapter.linear_in.weight")
        assert is_lora_adapter_param("decoder.layers.0.self_attention.linear_proj.adapter.linear_out.weight")

    def test_base_and_to_wrap_names_not_matched(self):
        # The wrapped base weight MUST NOT be classified as an adapter, or it would be
        # dropped from the rollout broadcast.
        assert not is_lora_adapter_param("decoder.layers.0.self_attention.linear_qkv.to_wrap.weight")
        assert not is_lora_adapter_param("decoder.layers.0.self_attention.linear_proj.to_wrap.weight")
        assert not is_lora_adapter_param("decoder.final_layernorm.weight")
        assert not is_lora_adapter_param("embedding.word_embeddings.weight")


class TestDeltaSkip:
    """Adapter mode skips the push when no adapter changed beyond threshold."""

    def test_unchanged_state_yields_empty_delta(self):
        state = {"a": torch.zeros(4, 8), "b": torch.zeros(8, 4)}
        delta, new_state = extract_lora_delta(state, {k: v.clone() for k, v in state.items()})
        assert delta == {}  # empty -> _push_lora_adapter_distributed early-returns on non-first sync
        assert set(new_state) == set(state)


class TestTargetModuleExpansion:
    """adapter_config.json target_modules must be HF names for SGLang's PEFT
    loader."""

    def test_qkv_and_proj_expand(self):
        out = convert_megatron_to_hf_target_modules(["linear_qkv", "linear_proj"])
        assert out == ["q_proj", "k_proj", "v_proj", "o_proj"]


class TestMergeContract:
    """The merge-mode fold must equal base + alpha/dim*(B @ A)."""

    def test_fully_async_fc1_merge_preserves_gate_up_rows(self, monkeypatch):
        from relax.backends.megatron.weight_update import common
        from relax.distributed.checkpoint_service.backends.device_direct import (
            DeviceDirectBackend,
            _load_megatron_dependencies,
        )

        prefix = "decoder.layers.0.mlp.linear_fc1"
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 4.0]])
        # Each TP rank owns one gate row and one up row of B. A is split along the LoRA rank.
        local_a, peer_a = a.chunk(2)
        local_b, peer_b = b[[0, 2]], b[[1, 3]]
        for shard in (local_a, local_b):
            shard.tensor_model_parallel = True
            shard.partition_dim = 0
        peers = {local_a.data_ptr(): peer_a, local_b.data_ptr(): peer_b}

        def gather(outputs, shard, *, group, async_op):
            if isinstance(outputs, torch.Tensor):
                outputs = outputs.chunk(2)
            outputs[0].copy_(shard)
            outputs[1].copy_(peers[shard.data_ptr()])

        monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
        monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")
        monkeypatch.setattr(common.dist, "all_gather", gather)
        monkeypatch.setattr(common.dist, "all_gather_into_tensor", gather)
        direct = DeviceDirectBackend.__new__(DeviceDirectBackend)
        direct.args = SimpleNamespace(lora_alpha=2, lora_rank=2)
        direct.model = None
        direct._megatron = _load_megatron_dependencies()
        params = [
            (f"{prefix}.adapter.linear_in.weight", local_a),
            (f"{prefix}.adapter.linear_out.weight", local_b),
        ]
        monkeypatch.setattr(direct._megatron, "named_params_and_buffers", lambda args, model: params)
        direct._lora_adapter_full = direct._collect_full_adapter_tensors()
        base = torch.arange(8, dtype=torch.float32).view(4, 2)
        expected = base + b @ a
        merged = direct._merge_full_base(f"{prefix}.to_wrap.weight", base)
        torch.testing.assert_close(merged, expected)

    def test_tp1_matches_real_loramerge(self):
        from megatron.bridge.peft.lora_merge import LoRAMerge

        torch.manual_seed(0)
        base = torch.randn(6, 5)
        b = torch.randn(6, 2)
        a = torch.randn(2, 5)
        alpha, r = 8, 2
        # Bridge derives TP=1 from a missing process group.
        merged = LoRAMerge().merge(base.float(), b.float(), a.float(), alpha, r, tp_group=None)
        expected = base + (alpha / r) * (b @ a)
        assert torch.allclose(merged, expected, atol=1e-5)

    @pytest.mark.parametrize("backend", ["colocate", "fully_async"])
    def test_sync_merge_calls_real_bridge_without_mutating_base(self, monkeypatch, backend):
        # Exercise the actual callers: testing LoRAMerge alone cannot catch
        # an obsolete keyword in Relax's colocated or distributed sync path.
        from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as iterator_module
        from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

        torch.manual_seed(9)
        base = torch.randn(6, 5)
        original = base.clone()
        a, b = torch.randn(2, 5), torch.randn(6, 2)
        name = "decoder.layers.0.self_attention.linear_proj.to_wrap.weight"
        prefix = iterator_module._base_param_prefix(name)
        if backend == "colocate":
            monkeypatch.setattr(iterator_module.mpu, "get_tensor_model_parallel_group", lambda: None)
            monkeypatch.setattr(iterator_module.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
            iterator = iterator_module.HfWeightIteratorBridge.__new__(iterator_module.HfWeightIteratorBridge)
            iterator._adapter_map = {prefix: {"in": "a", "out": "b"}}
            iterator.lora_alpha, iterator.lora_dim = 8, 2
            info = SimpleNamespace(name=name, attrs={"partition_dim": 1})
            merged = iterator._merge_base_with_adapter(info, base, {"a": a, "b": b}, torch.device("cpu"))
            assert merged.partition_dim == 1
        else:
            direct = DeviceDirectBackend.__new__(DeviceDirectBackend)
            direct.args = SimpleNamespace(lora_alpha=8, lora_rank=2)
            direct._megatron = SimpleNamespace(base_param_prefix=iterator_module._base_param_prefix)
            direct._lora_adapter_full = {prefix: {"in": a, "out": b}}
            merged = direct._merge_full_base(name, base)
        torch.testing.assert_close(merged, original + 4 * (b @ a))
        torch.testing.assert_close(base, original)


@pytest.fixture
def merge_entrypoints(monkeypatch):
    """Execute the production merge methods without importing Megatron/CUDA."""
    calls = []

    class LoRAMerge:
        # Deliberately use the Bridge API's strict signature: tp_size must fail.
        def merge(self, base_weight, linear_out, linear_in, alpha, dim, *, tp_group, scale=None):
            assert base_weight.dtype == linear_out.dtype == linear_in.dtype == torch.float32
            calls.append(tp_group)
            return base_weight + (alpha / dim) * (linear_out @ linear_in)

    module = ModuleType("megatron.bridge.peft.lora_merge")
    module.LoRAMerge = LoRAMerge
    monkeypatch.setitem(sys.modules, module.__name__, module)
    tp_group, etp_group = object(), object()
    mpu = SimpleNamespace(
        get_tensor_model_parallel_group=lambda: tp_group,
        get_expert_tensor_parallel_group=lambda: etp_group,
        get_expert_model_parallel_world_size=lambda: 2,
        get_expert_model_parallel_rank=lambda: 1,
    )
    namespace = {"torch": torch, "re": re, "mpu": mpu, "LoRAMerge": LoRAMerge}
    root = Path(__file__).resolve().parents[5]
    for path, class_name, method_name in (
        ("relax/distributed/checkpoint_service/backends/device_direct.py", "DeviceDirectBackend", "_merge_full_base"),
        (
            "relax/backends/megatron/weight_update/hf_weight_iterator_bridge.py",
            "HfWeightIteratorBridge",
            "_merge_base_with_adapter",
        ),
    ):
        tree = ast.parse((root / path).read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
        definitions = [
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_base_param_prefix"
        ]
        exec(compile(ast.Module(body=[*definitions, method], type_ignores=[]), str(root / path), "exec"), namespace)
    return SimpleNamespace(**namespace, calls=calls, tp_group=tp_group, etp_group=etp_group)


@pytest.mark.parametrize("expert", [False, True])
@pytest.mark.parametrize("entrypoint", ["dcs", "iterator"])
@pytest.mark.parametrize("paired", [False, True])
def test_lora_merge_entrypoints_preserve_weights_and_parallel_groups(merge_entrypoints, expert, entrypoint, paired):
    env = merge_entrypoints
    name = "decoder.layers.0.mlp.experts.linear_fc1.to_wrap.weight3" if expert else "linear_qkv.to_wrap.weight"
    prefix = env._base_param_prefix(name)
    base = torch.arange(30, dtype=torch.bfloat16).reshape(6, 5)
    original = base.clone()
    a, b = torch.ones(2, 5), torch.full((6, 2), 3.0)
    # EP rank 1 owns experts 2 and 3; weight3 must use local slice 1.
    linear_in = torch.stack([a * 9, a]) if expert else a
    linear_out = torch.stack([b * 7, b]) if expert else b
    args = SimpleNamespace(lora_alpha=8, lora_rank=2, num_experts=4)
    if entrypoint == "dcs":
        instance = SimpleNamespace(
            args=args,
            _lora_adapter_full={prefix: {"in": linear_in, "out": linear_out}} if paired else {},
            _megatron=SimpleNamespace(base_param_prefix=env._base_param_prefix, mpu=env.mpu),
        )
        result = env._merge_full_base(instance, name, base)
        expected_group = None
    else:
        instance = SimpleNamespace(
            args=args, lora_alpha=8, lora_dim=2, _adapter_map={prefix: {"in": "A", "out": "B"}} if paired else {}
        )
        info = SimpleNamespace(name=name, attrs={"tensor_model_parallel": True, "partition_dim": 0})
        result = env._merge_base_with_adapter(instance, info, base, {"A": linear_in, "B": linear_out}, "cpu")
        expected_group = env.etp_group if expert else env.tp_group
        if paired:
            assert not result.requires_grad
            assert result.tensor_model_parallel
            assert result.partition_dim == 0
    assert torch.equal(base, original)
    if paired:
        assert env.calls == [expected_group]
        assert result.dtype == base.dtype
        torch.testing.assert_close(result, (original.float() + 4 * (b @ a)).to(base.dtype))
    else:
        assert result is base
        assert env.calls == []


def test_adapter_splice_wrapper_forwards_bridge_export_options():
    from relax.utils.megatron_bridge_utils import _make_adapter_splice_wrapper

    bridge, model, excluded = object(), object(), {"mtp.layers.0.eh_proj"}
    tasks = {"layer": []}

    def build_tasks(self, megatron_model, conversion_tasks, *, exclude_adapter_base_prefixes):
        assert self is bridge
        assert megatron_model is model
        assert exclude_adapter_base_prefixes is excluded
        return conversion_tasks

    result = _make_adapter_splice_wrapper(build_tasks)(bridge, model, tasks, exclude_adapter_base_prefixes=excluded)
    assert result is tasks


class TestPrefixJoin:
    """Base weight and its adapter must resolve to the SAME prefix key for the
    merge lookup."""

    def test_base_and_adapter_prefixes_match(self):
        pytest.importorskip("megatron.bridge.peft.lora")
        from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import (
            _adapter_base_prefix,
            _base_param_prefix,
        )

        for module in ("linear_qkv", "linear_proj"):
            base = f"decoder.layers.0.self_attention.{module}.to_wrap.weight"
            a_in = f"decoder.layers.0.self_attention.{module}.adapter.linear_in.weight"
            a_out = f"decoder.layers.0.self_attention.{module}.adapter.linear_out.weight"
            key = _base_param_prefix(base)
            assert _adapter_base_prefix(a_in) == key
            assert _adapter_base_prefix(a_out) == key


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _consume_lora_tensor_payload(payload, result):
    from sglang.srt.utils import MultiprocessingSerializer

    tensors = MultiprocessingSerializer.deserialize(payload)
    result.put({name: tensor.tolist() for name, tensor in tensors.items()})


@pytest.fixture
def adapter_server_args(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    return SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=8,
        num_gpus_per_node=8,
        hf_checkpoint=str(tmp_path),
        sglang_hf_checkpoint=None,
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        qwen_ple_skip_frozen_sync=False,
        colocate=False,
        fp16=False,
        lora_rank=4,
        lora_adapter_mode=True,
        lora_target_modules=["linear_qkv"],
    )


@pytest.mark.parametrize("consumer", ["engine", "sync"])
def test_adapter_s3_metadata_preserves_model_source(monkeypatch, tmp_path, adapter_server_args, consumer):
    from relax.backends.megatron.weight_update.lora_adapter_sync import LoraAdapterSync
    from relax.backends.sglang.sglang_engine import _compute_server_args
    from relax.utils import s3_model_loader
    from relax.utils.model_source import ModelSource

    def download_metadata(uri, dest, **kwargs):
        Path(dest).mkdir(parents=True)
        (Path(dest) / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))

    monkeypatch.setattr(s3_model_loader, "_download_model_metadata_to_shm_once", download_metadata)
    args = adapter_server_args
    args.hf_checkpoint = "s3://bucket/qwen4/"
    args.model_source = ModelSource(args.hf_checkpoint)
    args.s3_model_shm_root = str(tmp_path)
    args.s3_model_download_workers = 1
    args.lora_target_modules = ["in_proj"]
    args.lora_alpha = 8
    args.lora_dropout = 0.0

    if consumer == "engine":
        server_args, _ = _compute_server_args(args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0)
        targets = server_args["lora_target_modules"]
        assert server_args["model_path"] == args.model_source.uri
    else:
        targets = LoraAdapterSync(args, model=None).config_dict()["target_modules"]

    assert targets == ["in_proj_qkvz", "in_proj_ba"]
    assert args.hf_checkpoint == args.model_source.uri


@pytest.mark.parametrize("tp_size,global_pp_size", [(1, 1), (4, 1), (4, 2)])
def test_colocate_adapter_tensor_rpc_roundtrip(monkeypatch, tmp_path, adapter_server_args, tp_size, global_pp_size):
    """Exercise the producer, HTTP body, installed schema, and independent TP
    consumers."""
    import multiprocessing

    from pydantic import TypeAdapter
    from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput
    from torch.multiprocessing import get_sharing_strategy

    from relax.backends.megatron.weight_update import update_weight_from_tensor as sync_module
    from relax.backends.sglang.sglang_engine import SGLangEngine, _compute_server_args
    from relax.distributed.ray.rollout import SglangConfig

    args = adapter_server_args
    args.sglang_pp_size = global_pp_size
    yaml_path = tmp_path / "sglang.yaml"
    yaml_path.write_text(
        f"""sglang:
  - name: actor
    engine_groups:
      - worker_type: regular
        num_gpus: {tp_size}
        num_gpus_per_engine: {tp_size}
        overrides:
          tp_size: {tp_size}
          pp_size: 1
          dp_size: 1
"""
    )
    model = SglangConfig.from_yaml(str(yaml_path)).models[0]
    model.resolve(args)
    group = model.engine_groups[0]
    server_args, _ = _compute_server_args(
        args,
        0,
        "localhost:8000",
        8001,
        "localhost",
        8002,
        base_gpu_id=0,
        sglang_overrides=group.overrides,
        num_gpus_per_engine=group.num_gpus_per_engine,
    )

    adapter = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.arange(16, dtype=torch.bfloat16).reshape(
            4, 4
        ),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.arange(16, dtype=torch.bfloat16).reshape(
            4, 4
        ),
    }
    config = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}
    calls = []

    def request(endpoint, body):
        assert endpoint == "load_lora_adapter_from_tensors"
        req = TypeAdapter(LoadLoRAAdapterFromTensorsReqInput).validate_python(json.loads(json.dumps(body)))
        assert req.config_dict == config
        assert len(req.serialized_named_tensors) == server_args["tp_size"] == tp_size
        context = multiprocessing.get_context("spawn")
        results = context.Queue()
        processes = [
            context.Process(target=_consume_lora_tensor_payload, args=(payload, results))
            for payload in req.serialized_named_tensors
        ]
        for process in processes:
            process.start()
        try:
            expected = {name: value.tolist() for name, value in adapter.items()}
            for _ in processes:
                assert results.get(timeout=120) == expected
            for process in processes:
                process.join(timeout=30)
                assert process.exitcode == 0
            assert {name: value.tolist() for name, value in adapter.items()} == expected
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            results.close()
        calls.append(req)
        return {"success": True}

    engine = object.__new__(SGLangEngine)
    engine._make_request = request
    unload = MagicMock(return_value={"success": True})
    updater = object.__new__(sync_module.UpdateWeightFromTensor)
    updater.args = args
    updater._ipc_gather_group = object()
    updater._ipc_gather_src = 0
    updater._ipc_engine = SimpleNamespace(
        load_lora_adapter_from_tensors=SimpleNamespace(remote=engine.load_lora_adapter_from_tensors),
        unload_lora_adapter=SimpleNamespace(remote=unload),
    )
    updater._lora_sync = SimpleNamespace(
        export_local_adapter=lambda _: adapter,
        gather_full_adapter=lambda value, all_gather: value,
        config_dict=lambda: config,
    )
    monkeypatch.setattr(sync_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(sync_module.dist, "get_world_size", lambda _: group.num_gpus_per_engine)
    monkeypatch.setattr(sync_module.ray, "get", lambda value: value)
    strategy = get_sharing_strategy()
    updater._push_lora_adapter({}, first_sync=True)
    adapter[next(iter(adapter))].add_(1)
    updater._push_lora_adapter({}, first_sync=False)
    assert len(calls) == 2
    unload.assert_called_once()
    assert get_sharing_strategy() == strategy


@pytest.mark.parametrize(
    "overrides,adapter_mode,error",
    [
        ({"tp_size": 2, "pp_size": 2}, True, "pp_size=1"),
        ({"tp_size": 4, "dp_size": 2}, True, "dp_size=1"),
        ({"tp_size": 2}, True, "tp_size to equal num_gpus_per_engine"),
        ({"tp_size": 2, "pp_size": 2}, False, None),
    ],
    ids=["pipeline-parallel", "data-parallel", "tp-allocation-mismatch", "merge-pp2"],
)
def test_lora_engine_effective_topology(adapter_server_args, overrides, adapter_mode, error):
    from relax.backends.sglang.sglang_engine import _compute_server_args

    args = adapter_server_args
    args.lora_adapter_mode = adapter_mode
    positional = (args, 0, "localhost:8000", 8001, "localhost", 8002)
    kwargs = dict(base_gpu_id=0, sglang_overrides=overrides, num_gpus_per_engine=4)
    if error:
        with pytest.raises(ValueError, match=error):
            _compute_server_args(*positional, **kwargs)
    else:
        server_args, _ = _compute_server_args(*positional, **kwargs)
        assert server_args["tp_size"] == 2
        assert server_args["pp_size"] == 2


def _colocate_delta_updater(monkeypatch, *, unchanged):
    """An adapter-mode updater whose delta decision is controlled by the
    caller."""
    sync_module = pytest.importorskip("relax.backends.megatron.weight_update.update_weight_from_tensor")

    updater = object.__new__(sync_module.UpdateWeightFromTensor)
    updater.weight_version = 3
    updater.weights_getter = lambda: {}
    updater._ipc_engine = None  # the IPC push returns after the collective gather
    updater._lora_sync = SimpleNamespace(
        adapter_loaded=True,
        prev_state=None,
        should_skip=lambda _params: (unchanged, {}),
        export_local_adapter=lambda _params: {},
        gather_full_adapter=lambda local, all_gather: local,
        config_dict=lambda: {},
    )
    calls = []

    def engine():
        return SimpleNamespace(
            pause_generation=SimpleNamespace(remote=lambda: calls.append(("pause_generation", ()))),
            flush_cache=SimpleNamespace(remote=lambda: calls.append(("flush_cache", ()))),
            continue_generation=SimpleNamespace(remote=lambda: calls.append(("continue_generation", ()))),
            update_weight_version=SimpleNamespace(
                remote=lambda version: calls.append(("update_weight_version", (version,)))
            ),
        )

    updater.rollout_engines = [engine(), engine()]
    monkeypatch.setattr(sync_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(sync_module.dist, "barrier", lambda **_kw: None)
    monkeypatch.setattr(sync_module.dist, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(sync_module, "get_gloo_group", lambda: object())
    monkeypatch.setattr(sync_module.ray, "get", lambda value: value)
    return updater, calls


def test_colocate_adapter_delta_skip_leaves_the_ordinal_alone(monkeypatch):
    """A skipped delta publishes nothing, so the consumed ordinal must not
    move.

    owner (yuanlehome, 2026-12-14, P2): ``_sync_lora_delta_only`` advanced
    ``weight_version`` before deciding to skip, so a step where no adapter
    parameter moved read v2 on the consumption side while generation still
    sampled v1 — every later age read one too high.
    """
    updater, calls = _colocate_delta_updater(monkeypatch, unchanged=True)
    updater._sync_lora_delta_only()
    assert updater.weight_version == 3  # nothing reached the engines
    names = [name for name, _ in calls]
    assert "pause_generation" not in names and "update_weight_version" not in names


def test_colocate_adapter_publish_advances_and_stamps_the_engine(monkeypatch):
    """A real publish advances the ordinal and stamps it on the engines.

    The adapter payload carries no version, so without the explicit stamp the
    engines keep labeling generation with the previous ordinal while the
    training side reads the advanced one (owner, 2026-12-14, P2).
    """
    updater, calls = _colocate_delta_updater(monkeypatch, unchanged=False)
    updater._sync_lora_delta_only()
    assert updater.weight_version == 4  # exactly one step, after the confirmed push
    # The stamp rides after the push and before generation resumes.
    names = [name for name, _ in calls]
    assert names.index("update_weight_version") < names.index("continue_generation")
    assert ("update_weight_version", ("4",)) in calls


def test_colocate_adapter_stamp_failure_keeps_every_rank_on_the_old_ordinal(monkeypatch):
    """A stamp only rank 0 can see must not leave the group split (owner
    review, 2026-12-15, P2).

    Only rank 0 issues ``update_weight_version``; with the verdict not shared,
    every other rank adopted the new ordinal and ``adapter_loaded`` while rank
    0 stayed on the old one — a group-wide inconsistency that persisted into
    the next sync. The stamp verdict is all-reduced before any rank adopts
    the ordinal.
    """
    updater, calls = _colocate_delta_updater(monkeypatch, unchanged=False)
    sync_module = pytest.importorskip("relax.backends.megatron.weight_update.update_weight_from_tensor")

    def fail_stamps(refs):
        if isinstance(refs, list) and refs and getattr(refs[0], "stamp", False):
            raise RuntimeError("engine rejected the stamp")
        return refs

    monkeypatch.setattr(sync_module.ray, "get", fail_stamps)
    # The stamp RPC returns a marker the failing ray.get can recognize; the
    # pause/flush awaits must still pass through. The calls list no longer
    # records the stamp, so the assertion below counts it via the marker.
    stamp_count = []

    def stamp_remote(version):
        stamp_count.append(version)
        return SimpleNamespace(stamp=True)

    for engine_stub in updater.rollout_engines:
        engine_stub.update_weight_version = SimpleNamespace(remote=stamp_remote)
    with pytest.raises(RuntimeError, match="LoRA adapter push to the rollout engines failed"):
        updater._sync_lora_delta_only()

    assert updater.weight_version == 3  # no rank adopted the unpublished ordinal
    assert stamp_count == ["4", "4"]  # both engines got the (failed) stamp
    names = [name for name, _ in calls]
    assert "continue_generation" in names  # generation resumed before the raise
