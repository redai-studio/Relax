# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.fsdp_turbo.performance import configure_model
from relax.backends.fsdp_turbo.performance_config import PerformanceConfig


def test_qsa_cp_overrides_preserve_unspecified_model_settings():
    plan = SimpleNamespace(qsa_sparse_gather=False, qsa_cp_query_chunk_size=None)
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=4, cp_plan=plan),
        relax_performance=PerformanceConfig(),
    )
    text = SimpleNamespace(qsa_sparse_gather=True, qsa_cp_query_chunk_size=96)
    configure_model(config, text)
    assert text.qsa_sparse_gather is False
    assert text.qsa_cp_query_chunk_size == 96

    plan.qsa_sparse_gather = None
    plan.qsa_cp_query_chunk_size = 64
    configure_model(config, text)
    assert text.qsa_sparse_gather is False
    assert text.qsa_cp_query_chunk_size == 64


@dataclass(frozen=True)
class _OpsConfig:
    chunk_gated_delta_rule: str | None = None
    rms_norm: str | None = None


@pytest.fixture
def registry(monkeypatch):
    # The CPU suite has no FSDPTurbo installation or accelerator libraries.
    registry = SimpleNamespace(get_ops_backend_config=Mock(), set_ops_backend_config=Mock())
    monkeypatch.setitem(sys.modules, "fsdp_turbo.ops.config", SimpleNamespace(OpsConfig=_OpsConfig))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.ops.registry", registry)
    return registry


def _configure_gdn(backend):
    config = SimpleNamespace(
        distributed=SimpleNamespace(ulysses_parallel_size=1),
        relax_performance=PerformanceConfig(gdn_implementation=backend),
    )
    configure_model(config, SimpleNamespace())


def _kernel(*, skip_recompute):
    raise AssertionError("Configuration must not execute a kernel")


_ASCENDC = "fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc"


def test_ascendc_preserves_other_ops(monkeypatch, registry):
    registry.get_ops_backend_config.return_value = _OpsConfig(chunk_gated_delta_rule="triton", rms_norm="eager")
    monkeypatch.setitem(sys.modules, _ASCENDC, SimpleNamespace(chunk_gated_delta_rule_ascendc=_kernel))
    _configure_gdn("ascendc")
    registry.set_ops_backend_config.assert_called_once_with(
        _OpsConfig(chunk_gated_delta_rule="ascendc", rms_norm="eager")
    )


def test_triton_without_existing_ops(monkeypatch, registry):
    registry.get_ops_backend_config.return_value = None
    monkeypatch.setitem(
        sys.modules, "fsdp_turbo.ops.fla_compat", SimpleNamespace(stock_chunk_gated_delta_rule=lambda: _kernel)
    )
    _configure_gdn("triton")
    registry.set_ops_backend_config.assert_called_once_with(_OpsConfig(chunk_gated_delta_rule="triton"))


def test_auto_leaves_ops_unchanged(registry):
    _configure_gdn("auto")
    registry.set_ops_backend_config.assert_not_called()


def test_missing_ascendc_does_not_change_ops(monkeypatch, registry):
    monkeypatch.setitem(sys.modules, _ASCENDC, None)
    with pytest.raises(ModuleNotFoundError, match="chunk_gated_delta_rule_ascendc"):
        _configure_gdn("ascendc")
    registry.set_ops_backend_config.assert_not_called()
