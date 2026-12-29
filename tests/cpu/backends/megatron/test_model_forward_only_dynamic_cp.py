# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Regression tests for dynamic-CP output handling in forward-only passes."""

from argparse import Namespace
from functools import partial, update_wrapper
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch


class _FakeIterator:
    micro_batch_indices = [[0]]

    def reset(self) -> None:
        pass


class _FakeModel(torch.nn.Module):
    def forward(self, **_) -> torch.Tensor:
        return torch.tensor([0.0])


@pytest.mark.parametrize("memory_level", [0, 1, 2])
@pytest.mark.parametrize(
    ("recipe", "dropout", "prefix", "wrapper", "training"),
    [
        (None, 0.0, "", None, False),
        ("blockwise", 0.0, "", None, True),
        ("blockwise", 0.0, "", "replay", True),
        ("blockwise", 0.0, "", "topk", True),
        ("blockwise", 0.1, "", None, False),
        ("blockwise", 0.0, "ref_", None, False),
        ("tensorwise", 0.0, "", None, False),
    ],
)
def test_forward_only_does_not_merge_dynamic_cp_aggregate_outputs(
    monkeypatch, memory_level, recipe, dropout, prefix, wrapper, training
):
    """Per-microbatch aggregates must not enter per-sample CP collectives."""
    model_module = pytest.importorskip("relax.backends.megatron.model")
    cp_utils = pytest.importorskip("relax.backends.megatron.cp_utils")
    events = []
    monkeypatch.setattr(
        model_module,
        "device_module",
        SimpleNamespace(empty_cache=lambda: events.append("release")),
        raising=False,
    )

    args = Namespace(
        allgather_cp=False,
        advantage_estimator="grpo",
        lora_dropout=0.0,
        use_rollout_sampling_replay=wrapper == "replay",
        rl_selective_logits=False,
        custom_megatron_before_log_prob_hook_path=None,
        data_pad_size_multiplier=1,
        dynamic_context_parallel=True,
        empty_unused_memory_level=memory_level,
        is_vl_model=False,
        micro_batch_size=1,
        qkv_format="thd",
        seq_length=8,
        use_dynamic_batch_size=True,
        use_rollout_entropy=False,
        uses_unsplit_forward=False,
    )
    batch = {
        "dynamic_cp_rank": 0,
        "dynamic_cp_size": 2,
        "full_loss_masks": None,
        "loss_masks": [torch.ones(2)],
        "max_seq_lens": None,
        "packed_seq_params": None,
        "padded_total_lengths": None,
        "response_lengths": [2],
        "tokens": torch.tensor([[1, 2, 3]]),
        "total_lengths": [3],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
    }
    iterator = _FakeIterator()
    fake_model = _FakeModel()

    monkeypatch.setattr(model_module, "get_batch", lambda *_, **__: batch)
    config = SimpleNamespace(
        timers=None,
        fp8="e4m3" if recipe else None,
        fp8_recipe=recipe,
        hidden_dropout=dropout,
        attention_dropout=0.0,
        recompute_granularity="full",
    )
    monkeypatch.setattr(model_module, "get_model_config", lambda _: config)
    monkeypatch.setattr(model_module.mpu, "is_pipeline_last_stage", lambda: True)

    def fake_forward_backward_func(**kwargs):
        assert fake_model.training is training
        assert config.recompute_granularity == (None if training else "full")
        output, callback = kwargs["forward_step_func"](iterator, fake_model)
        _, result = callback(output)
        events.append("forward")
        return [result]

    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: fake_forward_backward_func)

    def fail_if_merged(*_, **__):
        raise AssertionError("aggregate output entered dynamic_cp_merge_output")

    monkeypatch.setattr(cp_utils, "dynamic_cp_merge_output", fail_if_merged)

    def aggregate_callback(logits, **_):
        return torch.empty((0,), device=logits.device), {
            "sum_neg_log_prob": [torch.tensor([5.0])],
            "num_tokens": [torch.tensor([2])],
        }

    callback = aggregate_callback
    if wrapper == "replay":
        callback = partial(callback, use_rollout_sampling_replay=True)
    elif wrapper == "topk":
        topk = update_wrapper(partial(callback, with_topk=True), callback)
        callback = partial(topk, topk_k=4)
    result = model_module.forward_only(
        callback,
        args,
        [fake_model],
        [iterator],
        [1],
        store_prefix=prefix,
        per_sample_output=False,
        policy_log_probs=True,
    )

    assert result[prefix + "sum_neg_log_prob"][0].item() == 5.0
    assert result[prefix + "num_tokens"][0].item() == 2
    assert fake_model.training is True
    assert config.recompute_granularity == "full"
    assert events == ["forward"] + (["release"] if memory_level else [])


def test_forward_only_restores_recompute_on_error():
    model = pytest.importorskip("relax.backends.megatron.model")
    chunk = torch.nn.Sequential(torch.nn.Module(), torch.nn.Module())
    chunk.config = SimpleNamespace(recompute_granularity="full")
    chunk[0].config = chunk[1].config = SimpleNamespace(recompute_granularity="selective")
    chunk[0].moe_layer_recompute = True
    chunk[1].recompute_gdn = True

    with (
        pytest.raises(RuntimeError, match="forward failed"),
        model._forward_only_mode([chunk], chunk.config, keep_training=True),
    ):
        assert chunk.config.recompute_granularity is chunk[0].config.recompute_granularity is None
        assert not chunk[0].moe_layer_recompute and not chunk[1].recompute_gdn
        chunk.eval()
        raise RuntimeError("forward failed")

    assert chunk.training
    assert chunk.config.recompute_granularity == "full"
    assert chunk[0].config.recompute_granularity == "selective"
    assert chunk[0].moe_layer_recompute and chunk[1].recompute_gdn


def test_old_logprob_does_not_queue_te_recompute_state(monkeypatch):
    te = pytest.importorskip("transformer_engine.pytorch.distributed")
    from transformer_engine.common.recipe import Float8BlockScaling
    from transformer_engine.pytorch import quantization

    from relax.backends.megatron import model
    from relax.backends.megatron.loss import get_log_probs_and_entropy

    monkeypatch.setattr(quantization, "get_default_fp8_recipe", Float8BlockScaling)
    monkeypatch.setattr(te, "_get_cuda_rng_state", lambda **_: torch.get_rng_state())
    monkeypatch.setattr(te, "_set_cuda_rng_state", lambda state, **_: torch.set_rng_state(state))
    monkeypatch.setattr(te.activation_recompute_forward, "_is_first_fp8_module", [])
    chunk = torch.nn.Module()
    chunk.config = SimpleNamespace(
        fp8="e4m3", fp8_recipe="blockwise", hidden_dropout=0.0, attention_dropout=0.0, recompute_granularity="full"
    )
    args = Namespace(
        lora_dropout=0.0,
        custom_megatron_before_log_prob_hook_path=None,
        seq_length=1,
        micro_batch_size=1,
        use_rollout_sampling_replay=False,
        rl_selective_logits=False,
    )
    x = torch.ones(1, requires_grad=True)

    def forward():
        if chunk.training and chunk.config.recompute_granularity == "full":
            return te.checkpoint(torch.square, x)
        return x.square()

    def run_microbatch(**_):
        assert chunk.training and not torch.is_grad_enabled()
        forward()
        return []

    monkeypatch.setattr(model, "get_forward_backward_func", lambda: run_microbatch)
    monkeypatch.setattr(model.mpu, "is_pipeline_last_stage", lambda: False)
    for _ in range(3):
        model.forward_only(
            get_log_probs_and_entropy, args, [chunk], [_FakeIterator()], [1] * 20, policy_log_probs=True
        )
        assert chunk.config.recompute_granularity == "full"
        loss = forward()
        assert len(te.activation_recompute_forward._is_first_fp8_module) == 1
        loss.backward()
        assert not te.activation_recompute_forward._is_first_fp8_module


def test_dynamic_cp_writes_full_logprobs_to_transfer_queue(monkeypatch):
    from relax.backends.megatron import actor as actor_module

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(dynamic_context_parallel=True, qkv_format="thd")
    actor.data_system_client = SimpleNamespace(async_put=AsyncMock())
    monkeypatch.setattr(actor_module.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(actor_module.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(actor_module.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(actor_module.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(actor_module.mpu, "get_context_parallel_group", lambda: None)

    policy = [torch.tensor([-0.1, -0.2]), torch.tensor([-0.3, -0.4, -0.5])]
    output = {"log_probs": policy, "ref_log_probs": [row - 1 for row in policy]}
    actor._put_data_to_transfer_queue(
        output, SimpleNamespace(samples=[7, 3]), {"total_lengths": [6, 9], "response_lengths": [2, 3]}
    )

    written = actor.data_system_client.async_put.await_args.kwargs["data"]
    for key, rows in output.items():
        for actual, expected in zip(written[key].unbind(), rows, strict=True):
            torch.testing.assert_close(actual, expected)
