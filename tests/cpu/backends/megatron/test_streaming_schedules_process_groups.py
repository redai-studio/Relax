# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check streaming schedule finalization and offload guards on CPU."""

from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import streaming_schedules as schedules


@pytest.fixture(
    params=[
        schedules.streaming_forward_backward_no_pipelining,
        schedules.streaming_forward_backward_pipelining_without_interleaving,
    ]
)
def schedule(request):
    return request.param


@pytest.mark.parametrize("offload_enabled", [None, False])
def test_streaming_schedules_finalize_with_tensor_data_context_group(monkeypatch, schedule, offload_enabled):
    """New Megatron finalization needs the combined TP/DP/CP reduction group."""
    tp, dp_cp, tp_dp_cp = object(), object(), object()
    cp = SimpleNamespace(size=lambda: 2)
    calls = {"forward": 0, "backward": 0, "finalize": [], "tp_dp_cp": []}

    def data_group(*, with_context_parallel, partial_data_parallel=False):
        assert with_context_parallel and not partial_data_parallel
        return dp_cp

    def combined_group(**kwargs):
        calls["tp_dp_cp"].append(kwargs)
        return tp_dp_cp

    parallel_state = SimpleNamespace(
        get_tensor_model_parallel_group=lambda: tp,
        get_context_parallel_group=lambda: cp,
        get_embedding_group=lambda **kwargs: object(),
        get_position_embedding_group=lambda **kwargs: object(),
        get_pipeline_model_parallel_group=lambda: object(),
        get_data_parallel_group=data_group,
        get_tensor_and_data_parallel_group=combined_group,
        get_data_parallel_rank=lambda: 0,
    )

    def finalize(models, num_tokens, *, pg_collection, force_all_reduce):
        calls["finalize"].append((models, num_tokens, pg_collection, force_all_reduce))

    config = SimpleNamespace(
        no_sync_func=None,
        defer_embedding_wgrad_compute=False,
        finalize_model_grads_func=finalize,
        calculate_per_token_loss=True,
        overlap_p2p_comm=False,
        grad_sync_func=None,
        deallocate_pipeline_outputs=False,
    )
    if offload_enabled is not None:
        config.fine_grained_activation_offloading = offload_enabled
    communicator = SimpleNamespace(
        total_stages=2,
        current_stage=1,
        is_pp_first_stage=False,
        is_pp_last_stage=True,
        pp_group=object(),
        recv_forward=lambda *args: None,
        send_forward_recv_backward=lambda *args: None,
        send_backward_recv_forward=lambda *args: None,
        send_backward=lambda *args: None,
    )

    def forward_step(forward_fn, iterator, model, count, inputs, store, config, **kwargs):
        assert count == 1
        assert kwargs["cp_group_size"] == 2
        store.append(next(iterator))
        calls["forward"] += 1
        return torch.tensor(1.0), 7

    def backward_step(*args):
        calls["backward"] += 1

    # Keep the token accumulator on CPU without changing torch for other modules.
    def cpu_zeros(shape, *, dtype, device):
        return torch.zeros(shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(schedules, "torch", SimpleNamespace(zeros=cpu_zeros, int=torch.int))
    monkeypatch.setattr(schedules, "parallel_state", parallel_state)
    monkeypatch.setattr(schedules, "P2PCommunicator", lambda **kwargs: communicator)
    monkeypatch.setattr(schedules, "get_tensor_shapes", lambda **kwargs: [])
    monkeypatch.setattr(schedules, "forward_step", forward_step)
    monkeypatch.setattr(schedules, "backward_step", backward_step)
    model = SimpleNamespace(config=config)
    result = schedule(
        forward_step_func=None,
        data_iterator=iter(["first", "second"]),
        model=model,
        num_microbatches=99,
        seq_length=8,
        micro_batch_size=1,
        force_all_reduce=True,
    )

    assert result == ["first", "second"]
    assert calls["forward"] == calls["backward"] == 2
    assert calls["tp_dp_cp"] == [{"with_context_parallel": True}]
    assert len(calls["finalize"]) == 1
    models, num_tokens, groups, force_all_reduce = calls["finalize"][0]
    assert models == [model]
    assert num_tokens == 14
    assert force_all_reduce is True
    assert groups.tp is tp
    assert groups.cp is cp
    assert groups.dp_cp is dp_cp
    assert groups.tp_dp_cp is tp_dp_cp


@pytest.mark.parametrize("forward_only", [False, True])
def test_streaming_schedules_reject_activation_offload_before_consuming_data(schedule, forward_only):
    model = SimpleNamespace(config=SimpleNamespace(fine_grained_activation_offloading=True))
    # No CUDA or distributed doubles: the guard must run before either is used.
    # Reject the first call and later calls regardless of changing microbatch counts.
    for count in (2, 4, 1):
        data_iterator = iter(range(count))
        with pytest.raises(
            ValueError, match="Disable --fine-grained-activation-offloading or --use-dynamic-batch-size"
        ):
            schedule(
                forward_step_func=None,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=99,
                seq_length=8,
                micro_batch_size=1,
                forward_only=forward_only,
            )
        assert list(data_iterator) == list(range(count))
