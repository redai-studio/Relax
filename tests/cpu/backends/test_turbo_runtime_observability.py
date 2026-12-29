# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU regression tests for Turbo actor instrumentation."""

import json
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from relax.backends.fsdp_turbo import runtime_config
from relax.backends.fsdp_turbo.memory_snapshot import TurboTrainMemorySnapshot
from relax.backends.fsdp_turbo.profiling import TurboTrainProfiler


def _runtime_config_actor(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, list[str]]:
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.clip_grads", SimpleNamespace(clip_grad_norm=lambda: None))

    @dataclass
    class Run:
        manual_gc_interval: int = 0
        memory_snapshot: dict = field(default_factory=lambda: {"enable": True})

    @dataclass
    class Config:
        run: Run = field(default_factory=Run)
        memory = SimpleNamespace(chunk_batch=False, recompute=False, swap_activation=False)
        optimizer = SimpleNamespace(lr=0.01)

    args = SimpleNamespace(
        train_backend="fsdp_turbo",
        manual_gc=False,
        resource={"actor": [1, 1]},
        debug_rollout_only=False,
        save="out",
        save_interval=2,
        rotate_ckpt=False,
        load="in",
        no_save_optim=False,
        no_load_optim=False,
        global_batch_size=1,
        hf_checkpoint="model",
        num_rollout=2,
        num_epoch=1,
        loss_type="policy_loss",
    )
    actor = SimpleNamespace(
        args=args,
        turbo=SimpleNamespace(config=Config(), model=SimpleNamespace(config=SimpleNamespace())),
        tokenizer=SimpleNamespace(name_or_path="model"),
        optimizer=SimpleNamespace(param_groups=[{}]),
        lr_scheduler=None,
        _prefetch_module=None,
        _turbo_memory_snapshot=SimpleNamespace(window_suppressed=False),
        parallel_state=SimpleNamespace(world_size=1, get_group_size=lambda _: 1),
    )
    messages = []
    monkeypatch.setattr(runtime_config.logger, "info", messages.append)
    return actor, messages


def test_runtime_config_logs_native_adapter_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    actor, messages = _runtime_config_actor(monkeypatch)
    # A V4.1 adapter has no HF config. Its actual depth can differ from the checkpoint.
    actor.turbo.model = SimpleNamespace(model_args=SimpleNamespace(n_layers=4))
    actor.hf_config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=40))
    runtime_config.log_runtime_config(actor, 2, 0)
    prefix = "[fsdp_turbo] config.model.num_hidden_layers="
    [entry] = [json.loads(line.removeprefix(prefix)) for line in messages if line.startswith(prefix)]
    assert entry["value"] == 4


def test_runtime_config_logs_checkpoint_policy(monkeypatch):
    actor, messages = _runtime_config_actor(monkeypatch)
    args = actor.args

    def check(save, load):
        messages.clear()
        runtime_config.log_runtime_config(actor, 2, 0)
        for key, expected in (("save_optim", save), ("load_optim", load)):
            prefix = f"[fsdp_turbo] config.checkpoint.{key}="
            [payload] = [line.removeprefix(prefix) for line in messages if line.startswith(prefix)]
            assert json.loads(payload)["value"] is expected

    check(True, True)
    args.no_load_optim = True
    check(True, False)
    args.no_save_optim, args.no_load_optim = True, False
    check(False, True)
    args.load, args.save_interval, args.no_save_optim = None, None, False
    check(False, False)
    args.rotate_ckpt = True
    check(True, False)

    for suppressed in (False, True):
        actor._turbo_memory_snapshot.window_suppressed = suppressed
        messages.clear()
        runtime_config.log_runtime_config(actor, 2, 0)
        prefix = "[fsdp_turbo] config.run.memory_snapshot="
        [snapshot] = [json.loads(line.removeprefix(prefix)) for line in messages if line.startswith(prefix)]
        assert snapshot["configured"] == {"enable": True}
        assert snapshot["value"] == (None if suppressed else {"enable": True})
        assert ("--record-memory-history" in snapshot["source"]) is suppressed


def test_profiler_advances_once_per_step_and_flushes_last(monkeypatch):
    native = Mock()
    context = MagicMock()
    context.__enter__.return_value = native
    create = Mock(return_value=context)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.profiler", SimpleNamespace(create_profiler=create))
    config = SimpleNamespace(enabled=True, ranks=None, repeat=0, output_dir="out")
    profiler = TurboTrainProfiler(config)
    profiler.start_step()
    profiler.finish_step(last_step=False)
    context.__exit__.assert_not_called()
    profiler.start_step()
    profiler.finish_step(last_step=True)
    context.__exit__.assert_called_once()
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


@pytest.mark.parametrize(
    "mode", ["complete", "error", "filtered", "other_target", "dump_failure", "expired", "early_close"]
)
def test_snapshot_process_history_owns_selected_ranks(monkeypatch, tmp_path, mode):
    from relax.utils import profile_utils

    args = SimpleNamespace(
        record_memory_history=True,
        profile_target=["train_actor"] if mode == "other_target" else ["train_overall"],
        profile_ranks=[0],
        memory_recorder="torch",
        memory_snapshot_dir=str(tmp_path),
        memory_snapshot_path="snapshot.pickle",
        memory_snapshot_num_steps=2,
    )
    monkeypatch.delenv("RELAX_PROFILE_RANKS", raising=False)
    monkeypatch.delattr(profile_utils.torch._C, "_cuda_attach_out_of_memory_observer", raising=False)
    monkeypatch.setattr(profile_utils.torch.distributed, "get_rank", lambda group: int(mode == "filtered"))
    memory = Mock()
    monkeypatch.setattr(profile_utils.device_utils, "get_torch_device_module", lambda: SimpleNamespace(memory=memory))
    build = Mock()
    monkeypatch.setitem(
        sys.modules, "fsdp_turbo.training.memory_snapshot", SimpleNamespace(build_memory_snapshot_tracker=build)
    )
    first_step = 5 if mode == "expired" else 0
    snapshot = TurboTrainMemorySnapshot(
        SimpleNamespace(enable=True, end_step=8), "out", args=args, first_step=first_step
    )
    if mode == "early_close":
        snapshot.close()
        snapshot.close()
        memory._dump_snapshot.assert_not_called()
        assert memory._record_memory_history.call_count == 2
        memory._record_memory_history.assert_called_with(enabled=None)
        return
    if mode in ("error", "dump_failure"):
        if mode == "dump_failure":
            memory._dump_snapshot.side_effect = OSError("disk full")
        snapshot.on_error(0, RuntimeError("before window"))
    else:
        snapshot.start_step(first_step)
        snapshot.finish_step(first_step)
        snapshot.finish_rollout(first_step)
        memory._dump_snapshot.assert_not_called()
        if mode in ("filtered", "other_target", "expired"):
            build.return_value.on_step_end.assert_called_once_with(first_step)
            memory._record_memory_history.assert_not_called()
            return
        snapshot.finish_rollout(1)
    snapshot.on_error(1, RuntimeError("late error"))
    snapshot.close()
    build.assert_not_called()
    memory._dump_snapshot.assert_called_once()
    expected_step = 1 if mode == "complete" else 0
    assert memory._dump_snapshot.call_args.args[0].name.startswith(f"memory_snapshot_step{expected_step}_time")
    assert memory._record_memory_history.call_count == 2
    memory._record_memory_history.assert_called_with(enabled=None)


def test_memray_snapshot_closes_only_at_actor_shutdown(monkeypatch, tmp_path):

    tracker = MagicMock()
    monkeypatch.setitem(sys.modules, "memray", SimpleNamespace(Tracker=lambda **_: tracker))
    monkeypatch.delenv("RELAX_PROFILE_RANKS", raising=False)
    args = SimpleNamespace(
        record_memory_history=True,
        profile_target=["train_overall"],
        memory_recorder="memray",
        memory_snapshot_dir=str(tmp_path),
        memory_snapshot_path="memory.bin",
        memory_snapshot_num_steps=10,
    )
    snapshot = TurboTrainMemorySnapshot(SimpleNamespace(enable=True, end_step=2), "out", args=args, first_step=3)
    snapshot.start_step(3)
    tracker.__exit__.assert_not_called()
    snapshot.close()
    snapshot.close()
    tracker.__exit__.assert_called_once()


@pytest.mark.parametrize("stage", ["save_model", "update_weights", "dcp"])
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
    trainer.turbo = SimpleNamespace(swap_manager=Mock())
    trainer._train_sft = Mock(return_value=({}, True))
    trainer.optimizer = Mock(param_groups=[{"lr": 0.0}])
    trainer.rollout_manager = Mock()
    trainer.save_model = Mock()
    trainer.update_weights = Mock()
    if stage == "dcp":
        from torch.distributed.checkpoint.api import CheckpointException

        error = CheckpointException("save", {})
        stage = "save_model"
    else:
        error = RuntimeError("out of memory")
    getattr(trainer, stage).side_effect = error
    monkeypatch.setattr(actor, "Timer", lambda: Mock(start_time={}))
    monkeypatch.setattr(actor, "make_current_torch_device", lambda: "cpu")
    monkeypatch.setattr(actor, "is_sft_mode", lambda _: True)
    monkeypatch.setattr(actor, "should_save_checkpoint", lambda *_: True)
    monkeypatch.setattr(actor, "dist", Mock(is_initialized=lambda: True, get_rank=lambda: 1))
    with pytest.raises(type(error)) as caught:
        trainer.train(1)
    assert caught.value is error
    # A skipped update still ends the activation-cache iteration before checkpoint or weight sync.
    trainer.turbo.swap_manager.step_end.assert_called_once_with()
    tracker.on_error.assert_called_once_with(1, error)
    tracker.on_step_end.assert_not_called()
    tracker._stop_memory_history.assert_called_once_with()
    trainer._turbo_profiler.close.assert_called_once_with()
