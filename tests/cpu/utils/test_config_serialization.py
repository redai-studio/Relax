# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import enum
import os
import pickle
import sys
import types
from argparse import Namespace

import pytest
import torch

from relax.utils.config_serialization import (
    _DeferredEnum,
    _DeferredTorchDtype,
    can_skip_initial_colocate_weight_sync,
    dehydrate_config,
    rehydrate_config,
)


def test_dehydrate_and_rehydrate_megatron_enum_and_torch_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod_name = "megatron.core._test_fake_enums"
    fake_mod = types.ModuleType(fake_mod_name)

    class FakeAttnBackend(enum.Enum):
        flash = 1
        auto = 5

    FakeAttnBackend.__module__ = fake_mod_name
    FakeAttnBackend.__qualname__ = "FakeAttnBackend"
    fake_mod.FakeAttnBackend = FakeAttnBackend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    cfg = Namespace(
        attention_backend=FakeAttnBackend.flash,
        params_dtype=torch.bfloat16,
        plain_str="hello",
        plain_int=42,
        none_val=None,
    )

    dehydrated = dehydrate_config(cfg, strip_megatron=True, strip_torch=True)
    # Original namespace must not be mutated.
    assert cfg.attention_backend is FakeAttnBackend.flash
    assert cfg.params_dtype is torch.bfloat16

    assert isinstance(dehydrated.attention_backend, _DeferredEnum)
    assert isinstance(dehydrated.params_dtype, _DeferredTorchDtype)
    assert dehydrated.plain_str == "hello"
    assert dehydrated.plain_int == 42

    # Pickling the dehydrated config should not reference megatron or torch types.
    raw = pickle.dumps(dehydrated)
    assert b"FakeAttnBackend" in raw  # stored only as a plain string field
    restored = pickle.loads(raw)
    assert isinstance(restored.attention_backend, _DeferredEnum)
    assert isinstance(restored.params_dtype, _DeferredTorchDtype)

    rehydrate_config(restored)
    assert restored.attention_backend is FakeAttnBackend.flash
    assert restored.params_dtype is torch.bfloat16


def test_dehydrate_default_preserves_torch_dtype() -> None:
    cfg = Namespace(params_dtype=torch.float16)
    dehydrated = dehydrate_config(cfg)
    assert dehydrated.params_dtype is torch.float16


def _base_colocate_config(**overrides) -> Namespace:
    defaults = dict(
        colocate=True,
        fully_async=False,
        hybrid=False,
        debug_train_only=False,
        debug_rollout_only=False,
        loss_type="policy_loss",
        check_weight_update_equal=False,
        sglang_config=None,
        sglang_hf_checkpoint=None,
        sglang_load_format="auto",
        sglang_quantization=None,
        fp8=False,
        fp8_format=None,
        weight_sync_mode="full",
        lora_rank=0,
        genrm_model_path=None,
        genrm_instances=None,
        opd_teacher_load=None,
        opd_teacher_model_path=None,
        train_backend="megatron",
        hf_checkpoint="/models/base",
        ref_load=None,
        load=None,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_can_skip_initial_colocate_weight_sync_fresh_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RELAX_FORCE_INITIAL_WEIGHT_SYNC", raising=False)
    assert can_skip_initial_colocate_weight_sync(_base_colocate_config()) is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"colocate": False},
        {"fully_async": True},
        {"hybrid": True},
        {"debug_train_only": True},
        {"debug_rollout_only": True},
        {"loss_type": "sft"},
        {"loss_type": "dpo"},
        {"check_weight_update_equal": True},
        {"sglang_config": "custom.yaml"},
        {"sglang_hf_checkpoint": "/other/ckpt"},
        {"sglang_load_format": "dummy"},
        {"sglang_quantization": "fp8"},
        {"fp8": True},
        {"fp8_format": "e4m3"},
        {"weight_sync_mode": "delta"},
        {"lora_rank": 16},
        {"genrm_model_path": "/genrm"},
        {"opd_teacher_load": "/teacher"},
        {"train_backend": "fsdp_turbo"},
        {"hf_checkpoint": None},
        {"ckpt_step": 10},
        {"start_rollout_id": 3},
        {"rollout_external": True},
    ],
)
def test_can_skip_initial_colocate_weight_sync_guards(monkeypatch: pytest.MonkeyPatch, overrides: dict) -> None:
    monkeypatch.delenv("RELAX_FORCE_INITIAL_WEIGHT_SYNC", raising=False)
    assert can_skip_initial_colocate_weight_sync(_base_colocate_config(**overrides)) is False


def test_colocate_sync_uses_actor_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("RELAX_FORCE_INITIAL_WEIGHT_SYNC", raising=False)
    base = tmp_path / "base"
    other = tmp_path / "iter_0000001"
    for path in (base, other):
        path.mkdir()
        (path / "config.json").write_text("{}")

    cfg = _base_colocate_config(hf_checkpoint=str(base), load=str(tmp_path / "worker_only"))
    assert not can_skip_initial_colocate_weight_sync(cfg)
    cfg.load = str(other)
    assert not can_skip_initial_colocate_weight_sync(cfg)
    cfg.load, cfg.ref_load = None, str(other)
    assert not can_skip_initial_colocate_weight_sync(cfg)
    cfg.load = str(base)
    assert can_skip_initial_colocate_weight_sync(cfg)

    cfg.hf_checkpoint = cfg.load = str(other)
    assert can_skip_initial_colocate_weight_sync(cfg)
    (other / ".metadata").touch()
    assert not can_skip_initial_colocate_weight_sync(cfg)


def test_can_skip_initial_colocate_weight_sync_env_step_and_ckpt(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cfg = _base_colocate_config()
    assert can_skip_initial_colocate_weight_sync(cfg, starting_step=1) is False

    monkeypatch.setenv("RELAX_FORCE_INITIAL_WEIGHT_SYNC", "1")
    assert can_skip_initial_colocate_weight_sync(cfg) is False
    monkeypatch.delenv("RELAX_FORCE_INITIAL_WEIGHT_SYNC", raising=False)

    ckpt_dir = tmp_path / "mcore_ckpt"
    ckpt_dir.mkdir()
    # Directory exists without tracker -> fresh start, still safe.
    assert can_skip_initial_colocate_weight_sync(_base_colocate_config(load=os.fspath(ckpt_dir))) is True

    # Tracker present -> resuming from Megatron checkpoint, must NOT skip sync.
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("10\n", encoding="utf-8")
    assert can_skip_initial_colocate_weight_sync(_base_colocate_config(load=os.fspath(ckpt_dir))) is False


def test_lazy_train_actor_class_preserves_name_and_forwards() -> None:
    from relax.distributed.ray.actor_group import _make_lazy_train_actor_class

    cls = _make_lazy_train_actor_class("megatron")
    assert cls.__name__ == "MegatronTrainRayActor"
    assert _make_lazy_train_actor_class("fsdp").__name__ == "FSDPTrainRayActor"
    assert _make_lazy_train_actor_class("fsdp_turbo").__name__ == "FSDPTurboTrainRayActor"
    assert hasattr(cls, "init")
    assert hasattr(cls, "train")
    assert hasattr(cls, "update_weights")
    assert hasattr(cls, "sleep")
    assert hasattr(cls, "wake_up")
    assert hasattr(cls, "_invoke")


def test_lazy_algo_registry_mapping_interface() -> None:
    from relax.core.registry import ALGOS, ROLES

    assert "grpo" in ALGOS
    assert "sft" in ALGOS
    assert ROLES.actor in ALGOS["grpo"]
    assert ROLES.rollout in ALGOS["grpo"]
    assert ROLES.sft in ALGOS["sft"]
