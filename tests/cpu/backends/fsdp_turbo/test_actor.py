# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Actor initialization and CPU input placement for FSDPTurbo SFT."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import _kimi_sft_options
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions


def _shell(kimi, kind="AdamW", **over):
    from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor

    shell = object.__new__(FSDPTurboTrainRayActor)
    shell.args = SimpleNamespace(**over)
    shell._sft_options = _kimi_sft_options(kind) if kimi else SFTModelOptions()
    return shell


def test_kimi_visual_schedule_counts_text_participation(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    shell = _shell(True)
    shell._has_trainable_visual = False
    peer = [(True, False)]
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda group: 2)

    def gather(schedules, local, group):
        schedules[:] = [local, peer]

    monkeypatch.setattr(actor.dist, "all_gather_object", gather)
    shell._validate_visual_microbatches({}, [[0]])
    with pytest.raises(ValueError, match="visual forward participation"):
        shell._validate_visual_microbatches({}, [[0], [1]])
    shell._has_trainable_visual = True
    shell._sft_options = SFTModelOptions()
    with pytest.raises(ValueError, match="visual forward participation"):
        shell._validate_visual_microbatches({}, [[0]])


@pytest.mark.parametrize(("kind", "kimi"), [("AdamW", False), ("AdamWSwap", False), ("AdamWSwap", True)])
def test_actor_optimizer_factory(monkeypatch, kind, kimi) -> None:
    shell = _shell(kimi, kind)
    factories, create_optimizer, hook = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", SimpleNamespace(hook_optimizer_step=hook))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.factories", factories)
    monkeypatch.setitem(
        sys.modules,
        "fsdp_turbo.training.factories.optimizer_factory",
        SimpleNamespace(create_optimizer=create_optimizer),
    )
    legacy_create = factories.OptimizerFactory.create
    turbo = shell.turbo = torch.nn.Module()
    turbo.model = torch.nn.Linear(2, 2)
    turbo.model.bias.requires_grad_(False)
    optimizer = SimpleNamespace(
        optimizer_type=kind,
        prefetch_states_at_backward=None,
        resident_states_ratio=0.3,
        lr=1e-5,
        min_lr=1e-6,
        lr_scheduler_type="CosineAnnealingLR",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
    )
    config = turbo.config = SimpleNamespace(
        optimizer=optimizer,
        run=SimpleNamespace(max_steps=1000),
        distributed=SimpleNamespace(expert_parallel_size=64),
        dram_pool=object(),
        relax_performance=SimpleNamespace(adamw_fused=kind == "AdamW", adamw_foreach=None),
    )
    shell._prepare_model_for_training()
    assert shell._init_optimizer(shell.args, config) == (1000, 0.0)
    assert shell._prefetch_window is None and shell._prefetch_module is None
    if kimi:
        create_optimizer.assert_called_once_with(turbo, config=optimizer, ep_size=64, dram_pool=config.dram_pool)
        legacy_create.assert_not_called()
        assert shell.optimizer is create_optimizer.return_value
    else:
        create_optimizer.assert_not_called()
        legacy_create.assert_called_once()
        assert shell.optimizer is legacy_create.return_value
        if kind == "AdamWSwap":
            assert legacy_create.call_args.args[1] == [turbo.model.weight]
        else:
            assert legacy_create.call_args.kwargs["fused"]
    hook.assert_called_once_with(turbo, shell.optimizer)
    factories.SchedulerFactory.create.assert_called_once_with(
        "CosineAnnealingLR", shell.optimizer, T_max=1000, eta_min=optimizer.min_lr
    )


def _training_shell(kimi):
    shell = _shell(kimi, debug_train_only=True, offload_rollout=False, global_batch_size=2)
    shell._dp_size, shell._dp_rank = 1, 0
    shell._use_document_packing = False
    shell._rl_train_packing = None
    shell.turbo = torch.nn.Module()
    shell.turbo.model = torch.nn.Module()
    shell.turbo.model.gradient_checkpointing_enable = MagicMock()
    shell.turbo.config = SimpleNamespace(optimizer=SimpleNamespace(optimizer_type="AdamW"))
    shell._prepare_model_for_training()
    return shell


@pytest.mark.parametrize("kimi", [False, True])
def test_actor_checkpointing_and_queue_input_placement(monkeypatch, kimi):
    from relax.backends.fsdp_turbo import actor

    shell = _training_shell(kimi)
    enable = shell.turbo.model.gradient_checkpointing_enable
    if kimi:
        enable.assert_not_called()
    else:
        enable.assert_called_once_with(gradient_checkpointing_kwargs={"use_reentrant": False})

    shell.data_system_client = object()
    shell._same_data_group = None
    fetch = MagicMock(return_value=({"tokens": []}, None))
    monkeypatch.setattr(actor, "get_data_from_transfer_queue", fetch)
    monkeypatch.setattr(actor.dist, "all_reduce", lambda *args, **kwargs: None)
    shell._fetch_batch_with_agreement("sft", "train", ["tokens"], 2, 0)
    assert fetch.call_args.kwargs["post_process"] is (not kimi)


def test_debug_sft_keeps_ragged_inputs_on_cpu(monkeypatch):
    from relax.backends.fsdp_turbo import actor
    from relax.backends.fsdp_turbo.model_utils import _pad_batch, sft_step_supervised_tokens

    shell = _training_shell(kimi=True)
    batch = {"tokens": [[4, 5, 6], [7, 8]], "loss_masks": [[0, 1, 1], [0, 1]], "total_lengths": [3, 2]}
    monkeypatch.setattr(actor, "get_debug_data", lambda *a, **kw: batch)
    shell._train_actor = MagicMock()
    shell._train_rollout(0)
    data = shell._train_actor.call_args.args[1]
    assert sft_step_supervised_tokens(data) == 3
    ids, _ = _pad_batch(data["tokens"], torch.device("cpu"))
    torch.testing.assert_close(ids, torch.tensor([[4, 5, 6], [7, 8, 0]]))
    assert all(t.device.type == "cpu" for key in ("tokens", "loss_masks") for t in data[key])
