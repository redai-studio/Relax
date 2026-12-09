# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep the recipe's ATen settings scoped to the native schedule call."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from scripts.training.sft.qwen4_sft_gate_audit import _ForwardBackwardProbe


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
        probe = _ForwardBackwardProbe(scheduler, 0, aten_enabled=True, disable_uninitialized_fill=True)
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
        assert probe.receipt()["custom_kernels_determinism_guaranteed"] is False
    finally:
        torch.use_deterministic_algorithms(initial[0], warn_only=initial[1])
        torch.utils.deterministic.fill_uninitialized_memory = initial[2]
