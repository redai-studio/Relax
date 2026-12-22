# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Packing metrics follow the logical final stage under VPP."""

from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from relax.utils.training.indexer_replay import IndexerReplay


class _FakeModel:
    role = "actor"

    def __call__(self, *, fp32_output: bool = True, **_kwargs) -> torch.Tensor:
        return torch.ones(1, dtype=torch.float32 if fp32_output else torch.bfloat16)

    def zero_grad_buffer(self) -> None:
        pass


class _FakeOptimizer:
    def zero_grad(self) -> None:
        pass

    def step(self) -> tuple[bool, torch.Tensor, int]:
        return True, torch.tensor(1.0), 0


class _FakeScheduler:
    def step(self, increment: int) -> None:
        assert increment == 3


@pytest.mark.parametrize("num_model_chunks", [1, 2])
@pytest.mark.parametrize(
    ("chunked", "bf16", "replay", "score_centering", "expected_dtype"),
    [
        (False, True, False, False, torch.float32),
        (True, True, False, False, torch.bfloat16),
        (True, True, True, False, torch.bfloat16),
        (True, False, False, False, torch.float32),
        (False, True, False, True, torch.bfloat16),
    ],
)
def test_train_one_step_counts_each_logical_microbatch_once(
    monkeypatch, num_model_chunks, chunked, bf16, replay, score_centering, expected_dtype
):
    model_module = pytest.importorskip("relax.backends.megatron.model")

    args = Namespace(
        recompute_loss_function=False,
        advantage_estimator="score_centering" if score_centering else None,
        loss_type="policy_loss" if score_centering else "sft",
        allgather_cp=False,
        bf16=bf16,
        fp16=False,
        sft_chunked_logits=chunked,
        calculate_per_token_loss=False,
        check_for_nan_in_loss_and_grad=True,
        ci_test=False,
        custom_megatron_before_train_step_hook_path=None,
        data_pad_size_multiplier=1,
        decoder_seq_length=None,
        dynamic_context_parallel=False,
        enable_mtp_training=False,
        is_vl_model=False,
        mtp_only_training=False,
        micro_batch_size=1,
        qkv_format="thd",
        seq_length=8,
        task_type="causal_lm",
        use_opd=False,
        use_rollout_indexer_replay=replay,
        uses_unsplit_forward=False,
        use_dynamic_batch_size=False,
        opd_fkl_entropy_gate=False,
    )
    batch = {
        "full_loss_masks": None,
        "packed_seq_params": None,
        "tokens": torch.ones(1, 8),
    }
    num_microbatches = 3
    models = [_FakeModel() for _ in range(num_model_chunks)]
    data_iterators = [iter(()) for _ in range(num_model_chunks)]

    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(model_module, "get_batch", lambda *_args, **_kwargs: dict(batch))
    monkeypatch.setattr(model_module, "should_bypass_main_output_layer", lambda _args: chunked)
    monkeypatch.setattr(model_module, "_bypass_output_layer", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(
        model_module,
        "get_model_config",
        lambda _: SimpleNamespace(cross_entropy_loss_fusion=False),
    )
    monkeypatch.setattr(IndexerReplay, "forward_stage", lambda: nullcontext())
    monkeypatch.setattr(model_module.capture_hooks, "begin_step_for", lambda *_args: None)
    monkeypatch.setattr(model_module.capture_hooks, "end_step_for", lambda: None)
    monkeypatch.setattr(model_module, "maybe_verify_critic_value_head_movement", lambda *_args: None)
    monkeypatch.setattr(model_module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model_module.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model_module.torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(model_module.mpu, "get_data_parallel_group", lambda **_kwargs: object())
    monkeypatch.setattr(model_module.mpu, "is_pipeline_last_stage", lambda **_kwargs: True)
    monkeypatch.setattr(model_module.torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_module.torch.distributed, "get_world_size", lambda _group: 1)

    def fake_loss_function(_args, _batch, _num_microbatches, logits, **_kwargs):
        assert logits.dtype == expected_dtype
        return (
            logits.sum() * 0,
            1,
            {"keys": ["loss"], "values": torch.tensor([0.0, 1.0]), "num_tokens": torch.tensor(1)},
        )

    monkeypatch.setattr(model_module, "loss_function", fake_loss_function)

    def fake_forward_backward_func(**kwargs):
        losses = []
        for _ in range(num_microbatches):
            final_output = None
            final_loss_callback = None
            for chunk_id in range(num_model_chunks):
                output, loss_callback = kwargs["forward_step_func"](data_iterators[chunk_id], models[chunk_id])
                if chunk_id == num_model_chunks - 1:
                    final_output = output
                    final_loss_callback = loss_callback
            assert final_output is not None
            assert final_loss_callback is not None
            _, _, loss = final_loss_callback(final_output)
            losses.append(loss)
        return losses

    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: fake_forward_backward_func)

    metrics, _ = model_module.train_one_step(
        args,
        rollout_id=0,
        step_id=0,
        data_iterator=data_iterators,
        model=models,
        optimizer=_FakeOptimizer(),
        opt_param_scheduler=_FakeScheduler(),
        num_microbatches=num_microbatches,
        step_global_batch_size=3,
    )

    assert metrics["num_microbatches_mean"] == num_microbatches
    assert metrics["pack_tokens_mean"] == 8
    assert metrics["pack_tokens_max"] == 8


def test_vpp_critic_output_chunk_skips_sampling_references(monkeypatch):
    from relax.backends.megatron import data
    from relax.backends.megatron import model as model_module
    from relax.distributed import replay_manager
    from relax.distributed.replay_manager import ReplayConfig
    from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS

    args = Namespace(
        advantage_estimator="grpo",
        loss_type="value_loss",
        use_rollout_sampling_replay=True,
        use_rollout_indexer_replay=False,
        custom_megatron_before_train_step_hook_path=None,
        enable_mtp_training=False,
        use_dynamic_batch_size=False,
        seq_length=8,
        micro_batch_size=1,
        decoder_seq_length=None,
        mtp_only_training=False,
        use_opd=False,
        data_pad_size_multiplier=1,
        qkv_format="thd",
        allgather_cp=False,
    )
    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(data, "get_args", lambda: args)
    monkeypatch.setattr(replay_manager.replay_data_manager, "config", ReplayConfig(delivery="reference"))
    first = _FakeModel()
    first.role = "critic"
    last = SimpleNamespace(post_process=True, zero_grad_buffer=lambda: None)
    iterator = data.DataIterator({}, micro_batch_size=1)

    class BatchRequested(Exception):
        pass

    def get_next(keys):
        assert set(keys).isdisjoint((*SAMPLING_MASK_FIELDS, "rollout_replay_refs", "sampling_replay_partition"))
        raise BatchRequested

    monkeypatch.setattr(iterator, "get_next", get_next)

    def schedule(*, forward_step_func, model, **kwargs):
        forward_step_func(iterator, model[-1])

    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: schedule)
    with pytest.raises(BatchRequested):
        model_module.train_one_step(
            args, 0, 0, [iterator, iterator], [first, last], _FakeOptimizer(), _FakeScheduler(), 1, 1
        )
