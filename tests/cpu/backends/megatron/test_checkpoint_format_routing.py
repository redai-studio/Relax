# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Filesystem routing tests with minimal placeholder checkpoints.

Exercise the installed checkpoint module with placeholder checkpoint shards;
``.metadata`` routing uses a minimal real DCP save so storage validation runs.
"""

from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.checkpoint import save

from relax.backends.megatron import checkpoint
from relax.backends.megatron.model import _resolve_save_hf_path


def _files(path, names):
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}")
    return path


def test_checkpoint_actor_restart_supplies_unmarked_hybrid_layout(monkeypatch, tmp_path):
    """Bridge can build a hybrid decoder without setting the training CLI
    pattern."""
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("5")
    (tmp_path / "iter_0000005").mkdir()
    args = SimpleNamespace(load=str(tmp_path), hybrid_layer_pattern=None)
    model = [torch.nn.Module()]
    model[0].hybrid_layer_pattern = "G-G-G-*-"
    calls = []

    def native_load(*, restore_training_state=False, checkpoint_hybrid_pattern=None, **kwargs):
        calls.append((restore_training_state, checkpoint_hybrid_pattern))
        return 5, 0

    monkeypatch.setattr(checkpoint, "get_args", lambda: args)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", lambda *_: {})
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native_load)
    checkpoint.load_checkpoint(model, None, None, {}, False)
    args._actor_weight_version = 6
    args.use_precision_aware_optimizer = False
    checkpoint.load_checkpoint(model, Mock(), Mock(), {}, False)
    assert calls == [(False, None), (True, "G-G-G-*-")]


def _dcp(path):
    path.mkdir(parents=True, exist_ok=True)
    save({"model": torch.zeros(1)}, checkpoint_id=path)
    return path


def _route(monkeypatch, path, expected_path):
    args = SimpleNamespace(load=str(path), hf_checkpoint="base-model")
    monkeypatch.setattr(checkpoint, "get_args", lambda: args)
    hf = Mock(return_value=(0, 123))
    native = Mock(side_effect=AssertionError("unexpected Megatron load"))
    metadata = Mock(side_effect=AssertionError("unexpected LoRA metadata read"))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", hf)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", metadata)
    assert checkpoint.load_checkpoint([], None, None, {}, False) == (0, 123)
    assert hf.call_args.kwargs["load_path"] == expected_path
    assert hf.call_args.kwargs["args"] is args
    native.assert_not_called()
    metadata.assert_not_called()


@pytest.mark.parametrize("name", ["hf_model", "iter_0000082"])
def test_checkpoint_hf_directory_preserves_source(monkeypatch, tmp_path, name):
    path = _files(tmp_path / name, ["config.json", "model.safetensors"])
    _route(monkeypatch, path, str(path))


@pytest.mark.parametrize("template", ["exports", "exports/iter_{rollout_id:07d}"])
def test_checkpoint_hf_export_path_round_trip(monkeypatch, tmp_path, template):
    path = _resolve_save_hf_path(str(tmp_path / template), 82)
    _files(path, ["config.json", "model.safetensors"])
    _route(monkeypatch, path, str(path))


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
def test_checkpoint_native_markers_take_priority(monkeypatch, tmp_path, marker, with_hf):
    name = "native_root" if marker == "latest_checkpointed_iteration.txt" else "iter_0000082"
    path = tmp_path / name
    if marker == ".metadata":
        _dcp(path)
    else:
        _files(path, [marker])
    if marker == "latest_checkpointed_iteration.txt":
        (path / marker).write_text("82")
        (path / "iter_0000082").mkdir()
    elif marker == "metadata.json":
        (path / marker).write_text('{"sharded_backend": "torch_dist", "sharded_backend_version": 1}')
    if with_hf:
        _files(path, ["config.json", "model.safetensors"])
    monkeypatch.setattr(checkpoint, "get_args", lambda: SimpleNamespace(load=str(path)))
    metadata = Mock(return_value={"iteration": 82})
    native = Mock(return_value=(82, 456))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", metadata)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", Mock(side_effect=AssertionError("HF load")))
    assert checkpoint.load_checkpoint([], None, None, {}, False) == (82, 456)
    expected_dir = path / "iter_0000082" if marker == "latest_checkpointed_iteration.txt" else path
    metadata.assert_called_once_with(checkpoint.get_args(), [], expected_dir)
    native.assert_called_once()


@pytest.mark.parametrize("name,files", [("empty", []), ("iter_0000082", []), ("unknown", ["unrelated.txt"])])
def test_checkpoint_fallback_unchanged(monkeypatch, tmp_path, name, files):
    path = _files(tmp_path / name, files)
    _route(monkeypatch, path, None)


@pytest.mark.parametrize("marker", ["unrelated.txt", "metadata.json", ".metadata"])
def test_checkpoint_incomplete_iteration_propagates_error(monkeypatch, tmp_path, marker):
    path = tmp_path / "iter_0000082"
    if marker == ".metadata":
        _dcp(path)
    else:
        _files(path, [marker])
    monkeypatch.setattr(checkpoint, "get_args", lambda: SimpleNamespace(load=str(path)))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_metadata", lambda *_: {"iteration": 82})
    monkeypatch.setattr(
        checkpoint, "_load_checkpoint_megatron", Mock(side_effect=RuntimeError("incomplete checkpoint"))
    )
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", Mock(side_effect=AssertionError("HF load")))
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        checkpoint.load_checkpoint([], None, None, {}, False)


@pytest.mark.parametrize("skip_load", [False, True])
def test_checkpoint_lora_iteration_resume_order(monkeypatch, tmp_path, skip_load):
    path = _files(tmp_path / "iter_0000082", ["metadata.json", "config.json"])
    args = SimpleNamespace(load=str(path), hf_checkpoint="base-model")
    calls = []
    monkeypatch.setattr(checkpoint, "get_args", lambda: args)
    monkeypatch.setattr(
        checkpoint,
        "_load_checkpoint_metadata",
        lambda *_: {"args": {"relax_lora_checkpoint_metadata": {"format_version": 1}}},
    )
    monkeypatch.setattr(checkpoint, "_validate_lora_checkpoint_metadata", lambda *_: calls.append("validate"))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_hf", lambda **kw: calls.append(kw["load_path"]))
    for name in (
        "_patch_lora_checkpoint_state_dict",
        "_strict_lora_checkpoint_dcp_load",
        "_preserve_hybrid_optimizer_steps_on_load",
        "_validate_lora_model_state_load",
    ):
        monkeypatch.setattr(checkpoint, name, lambda *_: nullcontext())
    native = Mock(return_value=(82, 0), side_effect=lambda **kw: calls.append("native") or (82, 0))
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", native)
    assert checkpoint.load_checkpoint([], None, None, {}, skip_load) == (82, 0)
    assert calls == (["validate", "native"] if skip_load else ["validate", "base-model", "native"])
    assert native.call_args.kwargs["strict"] is True


@pytest.mark.parametrize("step", [0, 82])
def test_checkpoint_explicit_step_preserves_native_selection(tmp_path, step):
    path = _files(tmp_path / "hf_model", ["config.json", "model.safetensors"])
    (path / "iter_0000082").mkdir()
    state = checkpoint._checkpoint_load_state(str(path), Namespace(ckpt_step=step), False)
    assert state["megatron"] is bool(step)
    assert state["hf"] is (not step)
