# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the installed MCore checks with CPU tensors and a diagnostic sink.

The sink replaces rerun reporting only; bucket norms, deferred validation and
reset execute the actual image-built implementation.
"""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.distributed import param_and_grad_buffer as buffers
from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.rerun_state_machine import RerunMode


@pytest.fixture
def validator(monkeypatch):
    calls = []
    state = SimpleNamespace(mode=RerunMode.DISABLED, calls=calls)

    def validate_result(**kwargs):
        calls.append(kwargs)
        if kwargs["rejection_func"](kwargs["result"]) and kwargs["fatal"]:
            raise RuntimeError(kwargs["message"])

    state.get_mode = lambda: state.mode
    state.validate_result = validate_result
    monkeypatch.setattr(buffers, "get_rerun_state_machine", lambda: state)
    return state


def _group(values):
    group = object.__new__(buffers._ParamAndGradBucketGroup)
    group.buckets = [SimpleNamespace(grad_data=torch.tensor(value, dtype=torch.float32)) for value in values]
    group.is_first_batch = False
    group.per_param_grad_ready_counts = {}
    group.reset()
    return group


def test_deferred_grad_checks_drain_finite_norms_and_reset_stale_checks(validator):
    group = _group([[3.0, 4.0], [12.0, 5.0]])
    group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    assert not validator.calls
    buffers.finish_deferred_grad_checks([group])
    buffers.finish_deferred_grad_checks([group])
    assert not validator.calls

    # A reset starts a new accumulation window, discarding abandoned snapshots.
    group.buckets[0].grad_data.fill_(float("inf"))
    group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    group.reset()
    group.buckets[0].grad_data.fill_(1.0)
    group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    buffers.finish_deferred_grad_checks([group])
    assert not validator.calls


@pytest.mark.parametrize("value,label", [(float("nan"), "NaN"), (float("inf"), "Inf")])
def test_deferred_grad_checks_preserve_precollective_nonfinite_norms(validator, value, label):
    group = _group([[1.0], [value]])
    group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    assert not validator.calls
    # Communication or subsequent scaling must not overwrite the saved norm.
    group.buckets[1].grad_data.zero_()
    with pytest.raises(RuntimeError, match=f"{label}.*bucket #1"):
        buffers.finish_deferred_grad_checks([group])
    assert validator.calls[-1]["fatal"] is True
    calls = len(validator.calls)
    buffers.finish_deferred_grad_checks([group])
    assert len(validator.calls) == calls


def test_deferred_grad_checks_preserve_immediate_rerun_diagnostics(validator):
    validator.mode = RerunMode.VALIDATE_RESULTS
    group = _group([[float("nan")]])
    with pytest.raises(RuntimeError, match="NaN.*bucket #0"):
        group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    calls = len(validator.calls)
    buffers.finish_deferred_grad_checks([group])
    assert len(validator.calls) == calls


def test_ddp_finalization_checks_dense_and_expert_groups_after_collectives(validator):
    dense, expert = _group([[1.0]]), _group([[float("inf")]])
    completed = []
    for name, group in (("dense", dense), ("expert", expert)):
        group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
        # Isolate communication; deferred checking remains the real DDP path.
        group.finish_grad_sync = lambda force_all_reduce=False, name=name: completed.append(name)
    ddp = SimpleNamespace(bucket_groups=[dense], expert_parallel_bucket_groups=[expert])
    with pytest.raises(RuntimeError, match="Inf"):
        DistributedDataParallel.finish_grad_sync(ddp)
    assert completed == ["dense", "expert"]
