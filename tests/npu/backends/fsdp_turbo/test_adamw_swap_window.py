# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check AdamWSwap writeback ordering and numerical parity in the Turbo image."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
from fsdp_turbo.memory.swap_optimizer.swap_optimizer import _D2HWindow


class _Stream:
    def __init__(self):
        self.recorded = 0
        self.waited = []

    def record_event(self):
        self.recorded += 1
        return _Event(self.waited, self.recorded)


class _Event:
    def __init__(self, waits, index):
        self.waits = waits
        self.index = index

    def synchronize(self):
        self.waits.append(self.index)


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_writeback_waits_for_oldest_batch_across_steps(monkeypatch, limit: int) -> None:
    monkeypatch.setenv("FSDP_TURBO_D2H_WINDOW", str(limit))
    window = _D2HWindow.from_env()
    stream = _Stream()
    for chunks in (3, 0, 5):
        for _ in range(chunks):
            window.record(stream)
            assert stream.waited == list(range(1, stream.recorded - limit + 2))


def test_writeback_window_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("FSDP_TURBO_D2H_WINDOW", raising=False)
    assert _D2HWindow.from_env() is None
    for value in ("", "0"):
        monkeypatch.setenv("FSDP_TURBO_D2H_WINDOW", value)
        assert _D2HWindow.from_env() is None


@pytest.mark.parametrize("value", ["-1", "1.5"])
def test_invalid_writeback_window_reports_variable(monkeypatch, value: str) -> None:
    monkeypatch.setenv("FSDP_TURBO_D2H_WINDOW", value)
    with pytest.raises(ValueError, match="FSDP_TURBO_D2H_WINDOW"):
        _D2HWindow.from_env()


def _check_adamw_updates(rank: int) -> None:
    from fsdp_turbo.memory.swap_optimizer import AdamWSwap
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)
    torch.manual_seed(42)
    # Three chunks per step force the first window of four to span two steps.
    initial = torch.randn(3, 1024)
    gradients = torch.randn(3, *initial.shape)

    def run(limit: int):
        params = [torch.nn.Parameter(row.to("npu")) for row in initial]
        with patch.dict(os.environ, FSDP_TURBO_D2H_WINDOW=str(limit)):
            optimizer = AdamWSwap(params, chunk_numel=1024, resident_states_ratio=0.0)
            window = optimizer._d2h_window
            assert (window is None) == (limit == 0)
            previous = ()
            torch.npu.synchronize()
            for step in gradients:
                for param, grad in zip(params, step, strict=True):
                    param.grad = grad.to("npu")
                optimizer.step()
                if window is not None:
                    # Three new batches must retire all three events from the previous step.
                    pending = tuple(window.pending)
                    assert len(pending) == 3
                    assert all(old is not new for old in previous for new in pending)
                    previous = pending
            torch.npu.synchronize()
        return torch.stack(params).detach().cpu()

    expected = run(0)
    assert not torch.equal(expected, initial)
    torch.testing.assert_close(run(4), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
def test_writeback_window_preserves_adamw_updates() -> None:
    # Isolate the process-wide accelerator setup from other tests.
    mp.spawn(_check_adamw_updates, nprocs=1)
