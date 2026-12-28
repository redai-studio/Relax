# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


pytest.importorskip("megatron.core", exc_type=ImportError)


def test_gradient_finalization_releases_cache_before_collectives(monkeypatch):
    from relax.backends.megatron import model as module

    events = []
    model, num_tokens, pg_collection = object(), object(), object()
    monkeypatch.setattr(module.device_module, "empty_cache", lambda: events.append("release"))
    monkeypatch.setattr(module, "available_memory", lambda: {})

    def finalize(actual_model, actual_tokens, *, pg_collection, force_all_reduce):
        assert events == ["release"]
        assert actual_model is model
        assert actual_tokens is num_tokens
        assert pg_collection is expected_group
        assert force_all_reduce is True
        events.append("collective")

    expected_group = pg_collection
    monkeypatch.setattr(module, "finalize_model_grads", finalize)
    module._finalize_model_grads_with_memory_release(
        model, num_tokens, pg_collection=pg_collection, force_all_reduce=True
    )
    assert events == ["release", "collective"]


@pytest.mark.parametrize("level", [0, 1, 2])
def test_train_one_step_releases_cache_before_optimizer_collectives(monkeypatch, level):
    from relax.backends.megatron import model as module

    events = []
    args = Namespace(
        empty_unused_memory_level=level,
        custom_megatron_before_train_step_hook_path=None,
        ci_test=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        enable_mtp_training=False,
        use_dynamic_batch_size=False,
        use_rollout_indexer_replay=False,
        mtp_only_training=False,
    )
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module.capture_hooks, "begin_step_for", Mock())
    monkeypatch.setattr(module.capture_hooks, "end_step_for", Mock())
    monkeypatch.setattr(module, "maybe_verify_critic_value_head_movement", Mock())
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **_: False)
    monkeypatch.setattr(module, "_is_global_zero_token_step", lambda _: False)
    monkeypatch.setattr(module.device_module, "empty_cache", lambda: events.append("release"))
    memory_probe = Mock(return_value={"free_GB": 16})
    monkeypatch.setattr(module, "available_memory", memory_probe)

    def forward_backward(**_):
        events.append("backward")
        return []

    def optimizer_step():
        # NCCL norm reduction happens within this single optimizer step.
        expected = ["clear_model_grads", "clear_optimizer_grads", "backward"]
        assert events == expected + (["release"] if level else [])
        events.append("optimizer")
        return True, 2.0, 0

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: forward_backward)
    optimizer = SimpleNamespace(zero_grad=lambda: events.append("clear_optimizer_grads"), step=optimizer_step)
    scheduler = SimpleNamespace(step=lambda **_: events.append("scheduler"))
    model = SimpleNamespace(zero_grad_buffer=lambda: events.append("clear_model_grads"))
    result = module.train_one_step(args, 1, 0, [], [model], optimizer, scheduler, 1, 8)
    expected = ["clear_model_grads", "clear_optimizer_grads", "backward"]
    expected += (["release"] if level else []) + ["optimizer", "scheduler"]
    expected.extend(["clear_model_grads", "clear_optimizer_grads"])
    if level >= 2:
        expected.append("release")
    assert events == expected
    assert result == ({}, 2.0)
    assert memory_probe.call_count == (2 if level else 0)


@pytest.mark.parametrize(
    ("mode", "offload_master"),
    [
        ("legacy", None),
        ("disabled", None),
        ("zero_fraction", None),
        ("enabled", True),
        ("pre_forward_sync", False),
        ("mxfp8_overlap", False),
        ("mxfp8_no_overlap", True),
    ],
)
def test_train_one_step_offloads_between_updates_before_forward(monkeypatch, mode, offload_master):
    from relax.backends.megatron import model as module

    args = Namespace(
        empty_unused_memory_level=0,
        custom_megatron_before_train_step_hook_path=None,
        ci_test=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        reuse_grad_buf_for_mxfp8_param_ag=mode.startswith("mxfp8"),
        overlap_param_gather=mode == "mxfp8_overlap",
        enable_mtp_training=False,
        use_dynamic_batch_size=False,
        use_rollout_indexer_replay=False,
        mtp_only_training=False,
    )
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module.capture_hooks, "begin_step_for", Mock())
    monkeypatch.setattr(module.capture_hooks, "end_step_for", Mock())
    monkeypatch.setattr(module, "maybe_verify_critic_value_head_movement", Mock())
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **_: False)
    monkeypatch.setattr(module, "_is_global_zero_token_step", lambda _: False)

    events = []
    master_location = "cuda"

    def offload(*, offload_master):
        nonlocal master_location
        events.append(("offload", offload_master))
        if offload_master:
            master_location = "cpu"

    def forward_backward(**_):
        expected = [("offload", offload_master)] if offload_master is not None else []
        assert events == [*expected, "clear_model_grads", "clear_optimizer_grads"]
        assert master_location == ("cpu" if offload_master else "cuda")
        events.append("backward")
        return []

    def step():
        nonlocal master_location
        # The real optimizer reloads masters for the update. The next training
        # iteration must offload them again, not only on initial setup.
        master_location = "cuda"
        events.append("optimizer")
        return True, 2.0, 0

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: forward_backward)
    offload_call = Mock(side_effect=offload)
    optimizer = SimpleNamespace(
        zero_grad=lambda: events.append("clear_optimizer_grads"),
        step=step,
        offload_optimizer_state_for_forward=offload_call,
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: mode == "pre_forward_sync",
        mtp_only_training=False,
    )
    if mode != "legacy":
        optimizer.config = SimpleNamespace(
            chunked_optimizer_state_offload=mode != "disabled",
            optimizer_state_offload_fraction=0.0 if mode == "zero_fraction" else 1.0,
            mtp_only_training=False,
        )
    scheduler = SimpleNamespace(step=Mock())
    model = SimpleNamespace(zero_grad_buffer=lambda: events.append("clear_model_grads"))
    for step_id in range(2):
        events.clear()
        assert module.train_one_step(args, 1, step_id, [], [model], optimizer, scheduler, 1, 8) == ({}, 2.0)
    assert offload_call.call_count == (0 if offload_master is None else 2)
    assert scheduler.step.call_count == 2


@pytest.mark.parametrize(
    ("overlap_param_gather", "expected_offload_master"),
    [
        (False, True),
        (True, False),
    ],
)
def test_initialize_model_and_optimizer_offloads_after_mxfp8_sync(
    monkeypatch, overlap_param_gather, expected_offload_master
):
    from relax.backends.megatron import model as module

    events = []
    args = Namespace(
        task_type="causal_lm",
        fp8_param_gather=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        overlap_param_gather=overlap_param_gather,
    )
    model_chunk = SimpleNamespace()
    optimizer = SimpleNamespace(
        config=SimpleNamespace(chunked_optimizer_state_offload=True, optimizer_state_offload_fraction=1.0),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        offload_optimizer_state_for_forward=lambda *, offload_master: events.append(("offload", offload_master)),
    )
    scheduler = SimpleNamespace()
    monkeypatch.setattr(module.torch.version, "hip", None)
    monkeypatch.setattr(module, "_build_model_for_training", lambda *_: ([model_chunk], False))
    monkeypatch.setattr(module, "_build_training_optimizer", lambda *_: (optimizer, scheduler))
    monkeypatch.setattr(module, "is_rm_mode", lambda *_: False)
    monkeypatch.setattr(module, "clear_memory", lambda: events.append("clear_memory"))
    monkeypatch.setattr(module, "load_checkpoint", lambda *_, **__: (events.append("load_checkpoint") or 0, 0))
    monkeypatch.setattr(module, "_sync_loaded_mxfp8_params", lambda *_: events.append("sync_mxfp8"))

    out_model, out_opt, out_sched, iteration = module.initialize_model_and_optimizer(args, role="actor")
    assert (out_model, out_opt, out_sched, iteration) == ([model_chunk], optimizer, scheduler, 0)
    assert events == [
        "clear_memory",
        "load_checkpoint",
        "sync_mxfp8",
        ("offload", expected_offload_master),
        "clear_memory",
    ]


@pytest.mark.parametrize("no_save_optim", [True, False])
def test_save_offloads_optimizer_state_when_no_save_optim_enabled(monkeypatch, no_save_optim):
    from relax.backends.megatron import model as module

    events = []
    args = Namespace(
        task_type="causal_lm",
        no_save_optim=no_save_optim,
        reuse_grad_buf_for_mxfp8_param_ag=True,
        overlap_param_gather=False,
    )
    model_chunk = SimpleNamespace(role="actor")
    optimizer = SimpleNamespace(
        config=SimpleNamespace(chunked_optimizer_state_offload=True, optimizer_state_offload_fraction=1.0),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        offload_optimizer_state_for_forward=lambda *, offload_master: events.append(("offload", offload_master)),
    )
    monkeypatch.setattr(module, "validate_checkpoint_model", lambda *_: None)
    monkeypatch.setattr(module, "get_args", lambda: args)
    monkeypatch.setattr(module, "is_rm_mode", lambda *_: False)
    monkeypatch.setattr(module, "should_disable_forward_pre_hook", lambda *_: False)
    monkeypatch.setattr(module, "available_memory", lambda: {})
    monkeypatch.setattr(module, "clear_memory", lambda: events.append("clear_memory"))
    monkeypatch.setattr(module, "save_checkpoint", lambda *_, **__: events.append("save_checkpoint"))

    module.save(99, [model_chunk], optimizer, None)
    expected = ([("offload", True)] if no_save_optim else []) + ["clear_memory", "save_checkpoint"]
    assert events == expected
