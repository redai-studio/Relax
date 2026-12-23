# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU tests for FSDPTurbo actor initialization and final evaluation.

Rank 0 keeps Ray Serve alive until the final eval pass finishes: a transient
``/is_eval_done`` failure must retry inside the wait budget instead of aborting
(Ray tears Serve down once training exits and the final metric dies with it),
and explicit zero wait/poll settings must be honored instead of silently
falling back to the 1800s/10s defaults.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


requests = pytest.importorskip("requests")


class _MockLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return MagicMock(__name__=spec.name, __path__=[])

    def exec_module(self, module):
        pass


class _AutoMock:
    # The actor module pulls Linux/NPU-only imports at load time
    # (transfer_queue, sglang bindings, megatron, fcntl); mock those trees so
    # the actor can be imported without those dependencies on CPU.
    PREFIXES = ("transfer_queue", "sglang", "megatron", "fcntl", "resource", "pybase64")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.PREFIXES:
            return importlib.util.spec_from_loader(name, loader=_MockLoader())
        return None


def _load_actor():
    # Restore the interpreter state afterwards so the mocked bindings never
    # leak into other tests importing the same relax modules for real. Only
    # mock-tainted entries are dropped (the mocked third-party trees and the
    # relax modules that imported them); real third-party modules such as
    # torch must stay in sys.modules - C-extension packages crash when
    # re-imported after their sys.modules entry is dropped.
    saved_mods = dict(sys.modules)
    sys.meta_path.insert(0, _AutoMock())
    try:
        return importlib.import_module("relax.backends.fsdp_turbo.actor")
    finally:
        sys.meta_path.pop(0)
        for name in [name for name in sys.modules if name not in saved_mods]:
            module = sys.modules.get(name)
            if isinstance(module, MagicMock) or name.startswith("relax."):
                del sys.modules[name]


actor = _load_actor()


def _shell(**over):
    args = dict(eval_interval=10, num_rollout=100, final_eval_poll_interval=0.0, final_eval_wait_timeout=1.0)
    args.update(over)
    shell = object.__new__(actor.FSDPTurboTrainRayActor)
    shell.args = SimpleNamespace(**args)
    return shell


class _Resp:
    def __init__(self, payload=None):
        self._payload = payload or {}

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_final_eval_wait_honors_explicit_zero_timeout(monkeypatch):
    # ``or 1800.0``/``or 10.0`` swallowed explicit zero settings into the
    # default 30-minute wait; with zero the loop must return after one poll
    # without sleeping at all.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        return _Resp({"done": False})

    def _no_sleep(_seconds):
        raise AssertionError("explicit zero settings must not fall back to defaults")

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", _no_sleep)

    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=0.0, final_eval_poll_interval=0.0), "http://rollout"
    )
    assert polls == ["http://rollout/is_eval_done"]


def test_final_eval_wait_retries_transient_poll_failures(monkeypatch):
    # A transient /is_eval_done blip (Serve restart, 5xx, read timeout) used
    # to abort the wait while budget remained; the loop must keep polling
    # until the endpoint reports done.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        if len(polls) == 1:
            raise requests.ConnectionError("serve restarting")
        return _Resp({"done": True})

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=10.0, final_eval_poll_interval=0.0), "http://rollout"
    )
    assert len(polls) == 2


def test_final_eval_wait_gives_up_on_persistent_poll_failures(monkeypatch):
    # When every poll fails the loop must still bound itself by the wait
    # budget instead of spinning forever or aborting on the first error.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        raise requests.ConnectionError("serve down")

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    start = time.monotonic()
    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=0.2, final_eval_poll_interval=0.0), "http://rollout"
    )
    assert time.monotonic() - start < 5.0
    assert len(polls) >= 2


@pytest.mark.parametrize(("kind", "kimi"), [("AdamW", False), ("AdamWSwap", False), ("AdamWSwap", True)])
def test_actor_optimizer_factory(monkeypatch, kind, kimi) -> None:
    shell = _shell()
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
    if kimi:
        turbo.model._relax_kimi_sft = True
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
        relax_performance=SimpleNamespace(adamw_fused=kimi or kind == "AdamW", adamw_foreach=None),
    )
    shell._prepare_model_for_training()
    shell._init_optimizer(shell.args, config)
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
    shell = _shell(debug_train_only=True, offload_rollout=False, global_batch_size=2)
    shell._dp_size, shell._dp_rank = 1, 0
    shell._manual_gc = None
    shell._turbo_memory_snapshot = MagicMock()
    shell._turbo_profiler = MagicMock()
    shell._rl_train_packing = None
    shell._use_document_packing = False
    shell.turbo = torch.nn.Module()
    shell.turbo.model = torch.nn.Module()
    shell.turbo.model.gradient_checkpointing_enable = MagicMock()
    if kimi:
        shell.turbo.model._relax_kimi_sft = True
    shell.turbo.config = SimpleNamespace(optimizer=SimpleNamespace(optimizer_type="AdamW"))
    shell._prepare_model_for_training()
    return shell


@pytest.mark.parametrize("kimi", [False, True])
def test_actor_checkpointing_and_queue_input_placement(monkeypatch, kimi):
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
    from relax.backends.fsdp_turbo.model_utils import _pad_batch, sft_step_supervised_tokens

    shell = _training_shell(kimi=True)
    batch = {"tokens": [[4, 5, 6], [7, 8]], "loss_masks": [[0, 1, 1], [0, 1]], "total_lengths": [3, 2]}
    monkeypatch.setattr(actor, "get_debug_data", lambda *a, **kw: batch)
    shell._train_actor = MagicMock()
    shell.train(0)
    data = shell._train_actor.call_args.args[1]
    assert sft_step_supervised_tokens(data) == 3
    ids, _ = _pad_batch(data["tokens"], torch.device("cpu"))
    torch.testing.assert_close(ids, torch.tensor([[4, 5, 6], [7, 8, 0]]))
    assert all(t.device.type == "cpu" for key in ("tokens", "loss_masks") for t in data[key])
