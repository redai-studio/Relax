# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Filesystem routing tests; placeholder weights are not loadable models.

Exercise the checkpoint module with isolated dependencies and, when available,
the installed Megatron backend. Both modes use placeholder checkpoint shards.
"""

import ast
import importlib
import inspect
import os
import re
import string
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


def _load_functions(filename, names):
    path = Path(__file__).resolve().parents[4] / "relax/backends/megatron" / filename
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    module = ModuleType("_checkpoint_routing_" + path.stem)
    module.__dict__.update(
        Path=Path, os=os, re=re, string=string, Namespace=Namespace, nullcontext=nullcontext, inspect=inspect
    )
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), vars(module))
    return module


def _load_isolated_checkpoint(monkeypatch):
    """Import checkpoint.py through the normal importer without Megatron installed."""
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    from relax.utils.model_assets import checkpoint_base_requirements

    root = Path(__file__).resolve().parents[4]
    prefix = "relax.backends.megatron"
    cached = [name for name in sys.modules if name == prefix or name.startswith(prefix + ".")]

    def stub(name, path=None, **attributes):
        module = ModuleType(name)
        module.__path__ = [] if path is None else [str(path)]
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    stub("megatron")
    stub("megatron.training")
    stub("megatron.training.checkpointing", load_checkpoint=lambda: None, save_checkpoint=lambda: None)
    stub("megatron.training.global_vars", get_args=lambda: None)
    stub("relax.backends.megatron", root / "relax/backends/megatron")
    for name in cached:
        if name != prefix:
            monkeypatch.delitem(sys.modules, name)
    stub(
        "relax.models",
        root / "relax/models",
        CHECKPOINT_BASE_REQUIREMENTS=checkpoint_base_requirements(),
    )

    # Undo the module's existing global PyTorch patches when the test finishes.
    monkeypatch.setattr(EnumerableShardingSpec, "__post_init__", EnumerableShardingSpec.__dict__["__post_init__"])
    name = "_init_from_local_shards_and_global_metadata"
    monkeypatch.setattr(ShardedTensor, name, ShardedTensor.__dict__[name])
    try:
        return importlib.import_module(f"{prefix}.checkpoint")
    finally:
        for name in list(sys.modules):
            if name.startswith(prefix + "."):
                del sys.modules[name]


@pytest.fixture(params=["isolated", "module"])
def checkpoint(request, monkeypatch):
    if request.param == "module":
        pytest.importorskip("megatron.training.checkpointing", exc_type=ImportError)
        from relax.backends.megatron import checkpoint as module
    else:
        module = _load_isolated_checkpoint(monkeypatch)
    monkeypatch.setattr(module, "_collective_checkpoint_probe", lambda probe: probe(), raising=False)
    # These format-routing fixtures have placeholder metadata, not loadable
    # shards; actual storage validation is covered in test_checkpoint_preflight.
    monkeypatch.setattr(module, "_checkpoint_has_optimizer_state", lambda *args: True, raising=False)
    monkeypatch.setattr(module, "validate_native_checkpoint", lambda *args, **kwargs: {}, raising=False)
    monkeypatch.setattr(module, "is_rm_mode", lambda args: False, raising=False)
    monkeypatch.setattr(module, "_LORA_CHECKPOINT_METADATA_ATTR", "relax_lora_checkpoint_metadata", raising=False)
    monkeypatch.setattr(module, "logger", Mock(), raising=False)
    monkeypatch.setattr(module, "_alias_renamed_transfer_queue_enum", lambda: None, raising=False)
    monkeypatch.setattr(module, "_refill_frozen_ple_tables", lambda model: None, raising=False)
    return module


def _files(path, names):
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}")
    return path


def _route(checkpoint, monkeypatch, path, expected_path):
    args = SimpleNamespace(load=str(path), hf_checkpoint="base-model")
    monkeypatch.setattr(checkpoint, "get_args", lambda: args, raising=False)
    hf = Mock(return_value=(0, 123))
    native = Mock(side_effect=AssertionError("unexpected Megatron load"))
    metadata = Mock(side_effect=AssertionError("unexpected LoRA metadata read"))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", hf, raising=False)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native, raising=False)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", metadata, raising=False)
    assert checkpoint.load_checkpoint(None, None, None, {}, False) == (0, 123)
    assert hf.call_args.kwargs["load_path"] == expected_path
    assert hf.call_args.kwargs["args"] is args
    native.assert_not_called()
    metadata.assert_not_called()


@pytest.mark.parametrize("name", ["hf_model", "iter_0000082"])
def test_checkpoint_hf_directory_preserves_source(checkpoint, monkeypatch, tmp_path, name):
    path = _files(tmp_path / name, ["config.json", "model.safetensors"])
    _route(checkpoint, monkeypatch, path, str(path))


@pytest.mark.parametrize("template", ["exports", "exports/iter_{rollout_id:07d}"])
def test_checkpoint_hf_export_path_round_trip(checkpoint, monkeypatch, tmp_path, template):
    model = _load_functions("model.py", ["_resolve_save_hf_path"])
    path = model._resolve_save_hf_path(str(tmp_path / template), 82)
    _files(path, ["config.json", "model.safetensors"])
    _route(checkpoint, monkeypatch, path, str(path))


@pytest.mark.parametrize(
    "marker",
    [
        "latest_checkpointed_iteration.txt",
        "metadata.json",  # Megatron torch_dist (also the historical zarr backend).
        ".metadata",  # torch_dcp.
        "mp_rank_00/model_optim_rng.pt",
        "mp_rank_00_000/model_optim_rng.pt",
        "mp_rank_00_000_000/model_optim_rng.pt",
    ],
)
@pytest.mark.parametrize("with_hf", [False, True])
def test_checkpoint_native_markers_take_priority(checkpoint, monkeypatch, tmp_path, marker, with_hf):
    name = "native_root" if marker == "latest_checkpointed_iteration.txt" else "iter_0000082"
    path = _files(tmp_path / name, [marker])
    if marker == "latest_checkpointed_iteration.txt":
        (path / marker).write_text("82")
        (path / "iter_0000082").mkdir()
    elif marker == "metadata.json":
        (path / marker).write_text('{"sharded_backend": "torch_dist", "sharded_backend_version": 1}')
    if with_hf:
        _files(path, ["config.json", "model.safetensors"])
    monkeypatch.setattr(checkpoint, "get_args", lambda: SimpleNamespace(load=str(path)), raising=False)
    metadata = Mock(return_value={})
    native = Mock(return_value=(82, 456))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", metadata, raising=False)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native, raising=False)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", Mock(side_effect=AssertionError("HF load")), raising=False)
    assert checkpoint.load_checkpoint(None, None, None, {}, False) == (82, 456)
    expected_dir = path / "iter_0000082" if marker == "latest_checkpointed_iteration.txt" else path
    metadata.assert_called_once_with(checkpoint.get_args(), None, expected_dir)
    native.assert_called_once()


@pytest.mark.parametrize("name,files", [("empty", []), ("iter_0000082", []), ("unknown", ["unrelated.txt"])])
def test_checkpoint_fallback_unchanged(checkpoint, monkeypatch, tmp_path, name, files):
    path = _files(tmp_path / name, files)
    _route(checkpoint, monkeypatch, path, None)


@pytest.mark.parametrize("marker", ["unrelated.txt", "metadata.json", ".metadata"])
def test_checkpoint_incomplete_iteration_propagates_error(checkpoint, monkeypatch, tmp_path, marker):
    path = _files(tmp_path / "iter_0000082", [marker])
    monkeypatch.setattr(checkpoint, "get_args", lambda: SimpleNamespace(load=str(path)), raising=False)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", lambda *_: {}, raising=False)
    monkeypatch.setattr(
        checkpoint, "_load_checkpoint_megatron", Mock(side_effect=RuntimeError("incomplete checkpoint")), raising=False
    )
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", Mock(side_effect=AssertionError("HF load")), raising=False)
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        checkpoint.load_checkpoint(None, None, None, {}, False)


@pytest.mark.parametrize("skip_load", [False, True])
def test_checkpoint_lora_iteration_resume_order(checkpoint, monkeypatch, tmp_path, skip_load):
    path = _files(tmp_path / "iter_0000082", ["metadata.json", "config.json"])
    args = SimpleNamespace(load=str(path), hf_checkpoint="base-model")
    calls = []
    monkeypatch.setattr(checkpoint, "get_args", lambda: args, raising=False)
    monkeypatch.setattr(
        checkpoint,
        "_load_checkpoint_metadata",
        lambda *_: {"args": {"relax_lora_checkpoint_metadata": {"format_version": 1}}},
        raising=False,
    )
    monkeypatch.setattr(
        checkpoint, "_validate_lora_checkpoint_metadata", lambda *_: calls.append("validate"), raising=False
    )
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", lambda **kw: calls.append(kw["load_path"]), raising=False)
    for name in (
        "_patch_lora_checkpoint_state_dict",
        "_strict_lora_checkpoint_dcp_load",
        "_preserve_hybrid_optimizer_steps_on_load",
        "_validate_lora_model_state_load",
    ):
        monkeypatch.setattr(checkpoint, name, lambda *_: nullcontext(), raising=False)
    native = Mock(return_value=(82, 0), side_effect=lambda **kw: calls.append("native") or (82, 0))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native, raising=False)
    assert checkpoint.load_checkpoint(None, None, None, {}, skip_load) == (82, 0)
    assert calls == (["validate", "native"] if skip_load else ["validate", "base-model", "native"])
    assert native.call_args.kwargs["strict"] is True


@pytest.mark.parametrize("step", [0, 82])
def test_checkpoint_explicit_step_preserves_native_selection(checkpoint, tmp_path, step):
    path = _files(tmp_path / "hf_model", ["config.json", "model.safetensors"])
    (path / "iter_0000082").mkdir()
    state = checkpoint._checkpoint_load_state(str(path), Namespace(ckpt_step=step), False)
    assert state["megatron"] is bool(step)
    assert state["hf"] is (not step)
