# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from argparse import Namespace
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

from relax.backends.megatron import model as model_module
from relax.engine.sft.bootstrap import resolve_sft_num_rollout


@pytest.fixture
def sized_dataset(monkeypatch):
    module = ModuleType("relax.engine.sft.dataset.streaming")

    class SizedDataset:
        def __init__(self, path: int, **kwargs) -> None:
            self.size = path

        def __len__(self) -> int:
            return self.size

    module._build_reader = SizedDataset
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _reported_metrics(args, step: int, steps_per_rollout: int = 1) -> dict:
    defaults = dict(
        overlap_grad_reduce=False,
        align_grad_reduce=False,
        align_param_gather=False,
        overlap_param_gather=False,
        reset_optimizer_states=False,
        enable_mtp_training=False,
        global_batch_size=1,
        ci_test=False,
        ci_save_grad_norm=None,
        ci_load_grad_norm=None,
        timeline_dump_dir=None,
        use_megatron_fsdp=False,
        manual_gc=False,
        num_rollout=step + 1,
    )
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)

    captured = {}

    class _Iterator:
        rollout_data = {}

        def reset(self):
            pass

    def capture_log(_args, log_dict, step_key):
        captured[log_dict[step_key]] = log_dict

    rollout_id = step // steps_per_rollout
    with pytest.MonkeyPatch.context() as mp:
        from relax.utils.agentic_obs import train_hooks
        from relax.utils.tracing import train as tracing_train

        mp.setattr(train_hooks, "observe_train_step", lambda *a, **k: nullcontext())
        mp.setattr(tracing_train, "record_update", lambda *a, **k: nullcontext())
        config = SimpleNamespace(no_sync_func=None, param_sync_func=None)
        monkeypatch_values = {
            "get_args": lambda: args,
            "get_model_config": lambda _: config,
            "resident_sft_param_overlap_enabled": lambda _: False,
            "has_conditional_branch_sync": lambda _: False,
            "finalize_model_grads": lambda *a, **k: None,
            "should_disable_forward_pre_hook": lambda _: False,
            "enable_forward_pre_hook": lambda *a, **k: None,
            "disable_forward_pre_hook": lambda *a, **k: None,
            "train_one_step": lambda *a, **k: ({}, 0.0),
            "log_step_peak_memory": lambda *a, **k: nullcontext(),
            "train_range": lambda *a, **k: nullcontext(),
            "timer": lambda *a, **k: nullcontext(),
            "observe_step": lambda *a, **k: nullcontext(),
            "tracking_utils": SimpleNamespace(log=capture_log, flush_metrics=lambda *a, **k: None),
            "logger": SimpleNamespace(info=lambda *a, **k: None),
            "DataIterator": _Iterator,
            "StreamingTQIterator": type("StreamingTQIterator", (), {}),
            "ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY": "counts",
            "mpu": SimpleNamespace(
                get_data_parallel_rank=lambda **k: 0,
                get_tensor_model_parallel_rank=lambda: 0,
                get_pipeline_model_parallel_rank=lambda: 0,
                get_pipeline_model_parallel_world_size=lambda: 1,
                get_expert_model_parallel_rank=lambda: 0,
                get_context_parallel_rank=lambda: 0,
            ),
            "torch": SimpleNamespace(
                distributed=SimpleNamespace(get_rank=lambda **k: 0, group=SimpleNamespace(WORLD=object())),
                Tensor=type("Tensor", (), {}),
            ),
        }
        for name, value in monkeypatch_values.items():
            mp.setattr(model_module, name, value)
        model_module.train(
            rollout_id,
            [SimpleNamespace(train=lambda: None, role="actor", parameters=lambda: ())],
            SimpleNamespace(scale_loss=lambda value: value, param_groups=[]),
            SimpleNamespace(get_lr=lambda _group: 0.0),
            [_Iterator()],
            [1] * steps_per_rollout,
        )
    return captured[step]


@pytest.mark.parametrize("step", [0, 17, 240, 241, 722])
def test_sft_epoch_progress_reports_nondivisible_dataset(sized_dataset, step):
    args = Namespace(
        loss_type="sft", prompt_data=30890, rollout_batch_size=128, num_epoch=3, num_rollout=1000, generation_task=None
    )
    resolve_sft_num_rollout(args)

    assert args.num_rollout == 723
    assert args.num_rollout_per_epoch is None
    assert _reported_metrics(args, step)["train/cur_epoch"] == pytest.approx((step + 1) * 128 / 30890)


@pytest.mark.parametrize("eval_size,train_size,interval", [(None, 1024, 8), (128, 896, 7), (42, 982, None)])
def test_sft_epoch_progress_uses_training_split(sized_dataset, eval_size, train_size, interval):
    args = Namespace(
        loss_type="sft",
        prompt_data=1024,
        rollout_batch_size=128,
        num_epoch=3,
        num_rollout=1000,
        eval_size=eval_size,
        generation_task=None,
    )
    resolve_sft_num_rollout(args)

    assert args.num_rollout_per_epoch == interval
    assert _reported_metrics(args, 6)["train/cur_epoch"] == pytest.approx(7 * 128 / train_size)


def test_sft_epoch_progress_custom_dataset_clears_unknown_denominator():
    args = Namespace(
        loss_type="sft",
        custom_dataset_class_path="custom.Dataset",
        num_rollout=10,
        num_epoch=None,
        num_rollout_per_epoch_for_metrics=2,
        generation_task=None,
    )
    resolve_sft_num_rollout(args)

    assert args.num_rollout_per_epoch_for_metrics is None
    assert "train/cur_epoch" not in _reported_metrics(args, 0)


def test_epoch_progress_preserves_rl_multiple_updates_per_rollout():
    args = Namespace(num_rollout_per_epoch=10, generation_task=None)
    assert _reported_metrics(args, 7, steps_per_rollout=4)["train/cur_epoch"] == pytest.approx(0.2)


@pytest.mark.parametrize("interval,steps,boundaries", [("epoch", 31, [11, 21]), (10, 31, [10, 20, 30])])
def test_epoch_intervals_cover_nondivisible_training_without_changing_step_intervals(
    sized_dataset, interval, steps, boundaries
):
    from relax.engine.sft.runtime import should_run_sft_eval
    from relax.utils.training.intervals import should_save_checkpoint

    args = Namespace(
        loss_type="sft",
        prompt_data=2732,
        eval_size=70,
        rollout_batch_size=256,
        global_batch_size=256,
        num_epoch=3,
        num_rollout=None,
        save="ckpt",
        save_interval=interval,
        rotate_ckpt=False,
        eval_interval=interval,
        eval_prompt_data=None,
        generation_task=None,
    )
    resolve_sft_num_rollout(args)
    assert args.num_rollout == steps
    assert args._sft_train_dataset_size == 2662
    assert [s for s in range(steps + 1) if should_run_sft_eval(args, s)] == boundaries
    expected_saves = sorted({*boundaries, steps})
    assert [s for s in range(steps + 1) if should_save_checkpoint(args, s)] == expected_saves
    # A checkpoint at completed step 11 resumes with step 12, without replaying the boundary.
    assert [s for s in range(12, steps + 1) if should_save_checkpoint(args, s)] == expected_saves[1:]


def test_sft_explicit_steps_are_not_limited_to_one_dataset_epoch(tmp_path):
    import json

    data = tmp_path / "data.jsonl"
    data.write_text((json.dumps({"messages": [{"role": "user", "content": "hello"}]}) + "\n") * 32)
    args = Namespace(
        loss_type="sft",
        prompt_data=str(data),
        rollout_batch_size=32,
        num_epoch=None,
        num_rollout=200,
        generation_task=None,
    )
    resolve_sft_num_rollout(args)

    assert args.num_rollout == 200
    assert args.num_rollout_per_epoch == 1
