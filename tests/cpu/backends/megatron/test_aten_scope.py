# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""The optional Megatron F/B scope must preserve other training settings."""

import importlib.util
from pathlib import Path

import pytest
import torch


# Load the actual leaf module without the optional Megatron/CUDA package bootstrap.
_PATH = Path(__file__).resolve().parents[4] / "relax/backends/megatron/aten_scope.py"
_SPEC = importlib.util.spec_from_file_location("relax_megatron_aten_scope_test", _PATH)
_SCOPE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SCOPE)


def _state():
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.utils.deterministic.fill_uninitialized_memory,
    )


def _restore(state):
    torch.use_deterministic_algorithms(state[0], warn_only=state[1])
    torch.utils.deterministic.fill_uninitialized_memory = state[2]


@pytest.mark.parametrize("initial", [(False, False, True), (True, True, False)])
def test_aten_scope_default_preserves_other_training_settings(monkeypatch, initial):
    monkeypatch.delenv("RELAX_MEGATRON_SCOPED_ATEN_NO_FILL", raising=False)
    previous = _state()
    try:
        _restore(initial)
        with _SCOPE.scoped_aten_no_fill():
            assert _state() == initial
        assert _state() == initial
    finally:
        _restore(previous)


@pytest.mark.parametrize(
    "initial,fail",
    [((False, False, True), False), ((False, False, True), True), ((True, True, False), False)],
)
def test_aten_scope_opt_in_restores_settings_before_optimizer(monkeypatch, initial, fail):
    monkeypatch.setenv("RELAX_MEGATRON_SCOPED_ATEN_NO_FILL", "1")
    previous = _state()
    try:
        _restore(initial)
        if fail:
            with (
                pytest.raises(ArithmeticError, match="schedule failed"),
                _SCOPE.scoped_aten_no_fill(),
            ):
                assert _state() == (True, False, False)
                raise ArithmeticError("schedule failed")
        else:
            with _SCOPE.scoped_aten_no_fill():
                assert _state() == (True, False, False)
        # The caller's optimizer runs after this scope, with its original settings.
        assert _state() == initial
    finally:
        _restore(previous)
