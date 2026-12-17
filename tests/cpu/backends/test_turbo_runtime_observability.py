# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU regression tests for Turbo actor instrumentation."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.fsdp_turbo.memory_snapshot import TurboTrainMemorySnapshot
from relax.backends.fsdp_turbo.profiling import TurboTrainProfiler
from relax.backends.fsdp_turbo.runtime_config import _optimizer_checkpoint_policy


def test_optimizer_checkpoint_policy():
    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        resource={"actor": [1, 1]},
        debug_rollout_only=False,
        save="out",
        save_interval=2,
        rotate_ckpt=False,
        load="in",
        no_save_optim=False,
        no_load_optim=False,
    )
    assert _optimizer_checkpoint_policy(args) == (True, None)
    args.no_load_optim = True
    assert _optimizer_checkpoint_policy(args) == (True, False)
    args.no_save_optim, args.no_load_optim = True, False
    assert _optimizer_checkpoint_policy(args) == (False, None)
    args.load, args.save_interval, args.no_save_optim = None, None, False
    assert _optimizer_checkpoint_policy(args) == (False, False)
    args.rotate_ckpt = True
    assert _optimizer_checkpoint_policy(args) == (True, False)


def test_profiler_advances_once_per_step_and_flushes_last(monkeypatch):
    native = Mock()
    create = Mock(return_value=nullcontext(native))
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.profiler", SimpleNamespace(create_profiler=create))
    config = SimpleNamespace(enabled=True, ranks=None, repeat=0, output_dir="out")
    profiler = TurboTrainProfiler(config)
    profiler.start_step()
    profiler.finish_step(last_step=False)
    profiler.start_step()
    profiler.finish_step(last_step=True)
    profiler.start_step()
    create.assert_called_once_with(config)
    native.step.assert_called_once_with()


def test_snapshot_uses_absolute_rollout_id_and_stops_after_end(monkeypatch):
    tracker = Mock(_history_state="recording")
    build = Mock(return_value=tracker)
    monkeypatch.setitem(
        sys.modules, "fsdp_turbo.training.memory_snapshot", SimpleNamespace(build_memory_snapshot_tracker=build)
    )
    snapshot = TurboTrainMemorySnapshot(SimpleNamespace(enable=True, end_step=8), "out")
    snapshot.start_step(8)
    assert tracker.micro_step == 8
    snapshot.finish_step(8)
    snapshot.start_step(9)
    snapshot.close()
    tracker.on_step_start.assert_called_once_with()
    tracker.on_step_end.assert_called_once_with(8)
    tracker._stop_memory_history.assert_called_once_with()


@pytest.mark.parametrize("stage", ["save_model", "update_weights"])
def test_actor_reports_snapshot_error_before_closing(monkeypatch, stage):
    from relax.backends.fsdp_turbo import actor

    tracker = Mock(_history_state="recording")
    monkeypatch.setitem(
        sys.modules,
        "fsdp_turbo.training.memory_snapshot",
        SimpleNamespace(build_memory_snapshot_tracker=lambda *_: tracker),
    )
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(num_rollout=2, max_tokens_per_gpu=32, debug_train_only=False)
    trainer._manual_gc = None
    trainer._turbo_profiler = Mock()
    trainer._turbo_memory_snapshot = TurboTrainMemorySnapshot(SimpleNamespace(enable=True, end_step=1), "out")
    trainer._phase_offload = False
    trainer._train_rollout = lambda step: trainer._train_actor(step, {"total_lengths": [1]})
    trainer._aligned_microbatches = Mock(return_value=[[0]])
    trainer._mean_data_count = Mock(return_value=1)
    trainer._train_sft = Mock(return_value=({}, True))
    trainer.optimizer = Mock(param_groups=[{"lr": 0.0}])
    trainer.rollout_manager = Mock()
    trainer.save_model = Mock()
    trainer.update_weights = Mock()
    error = RuntimeError("out of memory")
    getattr(trainer, stage).side_effect = error
    monkeypatch.setattr(actor, "Timer", lambda: Mock(start_time={}))
    monkeypatch.setattr(actor, "make_current_torch_device", lambda: "cpu")
    monkeypatch.setattr(actor, "is_sft_mode", lambda _: True)
    monkeypatch.setattr(actor, "should_save_checkpoint", lambda *_: True)
    monkeypatch.setattr(actor, "dist", Mock(is_initialized=lambda: True, get_rank=lambda: 1))
    with pytest.raises(RuntimeError, match="out of memory"):
        trainer.train(1)
    tracker.on_error.assert_called_once_with(1, error)
    tracker.on_step_end.assert_not_called()
    tracker._stop_memory_history.assert_called_once_with()
    trainer._turbo_profiler.close.assert_called_once_with()
