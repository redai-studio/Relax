# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep the recipe's ATen settings scoped to the native schedule call."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from scripts.training.sft import qwen4_sft_hooks


@pytest.mark.parametrize("fail_schedule", [False, True])
def test_qwen4_sft_schedule_restores_aten_settings_before_optimizer(monkeypatch, fail_schedule):
    # Isolate the CUDA-backed schedule factory, not the torch settings under test.
    backend = ModuleType("relax.backends.megatron.model")
    package = ModuleType("relax.backends.megatron")
    package.model = backend
    monkeypatch.setitem(sys.modules, "relax.backends.megatron", package)
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.model", backend)
    observed = []

    def schedule(*, forward_only):
        assert forward_only is False
        observed.append(
            (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.utils.deterministic.fill_uninitialized_memory,
            )
        )
        if fail_schedule:
            raise ArithmeticError("schedule failed")
        return 42

    def factory():
        return schedule

    backend.get_forward_backward_func = factory
    scheduler = SimpleNamespace()
    initial = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.utils.deterministic.fill_uninitialized_memory,
    )
    try:
        torch.use_deterministic_algorithms(False)
        torch.utils.deterministic.fill_uninitialized_memory = True
        qwen4_sft_hooks._ForwardBackwardScope(scheduler)
        wrapped = backend.get_forward_backward_func()
        if fail_schedule:
            with pytest.raises(ArithmeticError, match="schedule failed"):
                wrapped(forward_only=False)
        else:
            assert wrapped(forward_only=False) == 42
        assert observed == [(True, False, False)]
        # The optimizer executes after this call, including an error handler's cleanup.
        assert torch.are_deterministic_algorithms_enabled() is False
        assert torch.is_deterministic_algorithms_warn_only_enabled() is False
        assert torch.utils.deterministic.fill_uninitialized_memory is True
        assert backend.get_forward_backward_func is factory
        assert vars(scheduler) == {}
    finally:
        torch.use_deterministic_algorithms(initial[0], warn_only=initial[1])
        torch.utils.deterministic.fill_uninitialized_memory = initial[2]


def test_qwen4_sft_hook_warms_once_and_scopes_each_update(monkeypatch):
    backend = ModuleType("relax.backends.megatron.model")
    package = ModuleType("relax.backends.megatron")
    package.model = backend
    monkeypatch.setitem(sys.modules, "relax.backends.megatron", package)
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.model", backend)
    observed = []

    def state():
        return (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.utils.deterministic.fill_uninitialized_memory,
        )

    def schedule(*, forward_only):
        assert forward_only is False
        observed.append(state())

    backend.get_forward_backward_func = lambda: schedule
    warmups = []
    # GPU warmup is the expensive boundary; the hook and torch state changes are real.
    monkeypatch.setattr(qwen4_sft_hooks, "_warm_moe_permutations", lambda args: warmups.append(args))
    args = SimpleNamespace(deterministic_mode=False, fully_async=False, use_dynamic_batch_size=True)
    scheduler = SimpleNamespace()
    initial = state()
    for rollout_id in (0, 1):
        qwen4_sft_hooks.before_train_step(args, rollout_id, 0, [], None, scheduler)
        backend.get_forward_backward_func()(forward_only=False)
        assert state() == initial
    assert warmups == [args]
    assert observed == [(True, False, False), (True, False, False)]
