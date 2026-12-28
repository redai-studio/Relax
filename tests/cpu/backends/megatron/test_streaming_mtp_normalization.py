# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the production train loop's MTP window boundary on CPU.

The scheduler double supplies only Megatron's external scaling contract: main
and independently injected auxiliary gradients are divided by K.
"""

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import model as model_module
from relax.utils import misc
from relax.utils.data.stream_dataloader import MicroBatchListIterator, StreamingTQIterator
from tests.cpu.backends.megatron._mtp_train import run_mtp_train


class _Stream(StreamingTQIterator):
    def __init__(self, coefficients, events, window=0):
        self.loss_scale = 0.25
        self.window_quota = sum(value is not None for value in coefficients)
        self.window = window
        self.events = events
        self.offset = 0
        self.mbs = [
            (
                {
                    "pg": 999.0 if value is None else 2.0 * value,
                    "mtp": 999.0 if value is None else float(value),
                    "tokens": torch.zeros(1, 1, dtype=torch.long),
                    "full_loss_masks": torch.ones(1, 1),
                    "__is_dummy__": value is None,
                    "__loss_scale__": self.loss_scale,
                },
                object(),
            )
            for value in coefficients
        ]

    def __iter__(self):
        return self

    @property
    def mb_count(self):
        return self.offset

    def __next__(self):
        if self.offset == len(self.mbs):
            self.events.append(("drained", self.window))
            raise StopIteration
        self.events.append(("fetch", self.window, self.offset))
        batch = self.mbs[self.offset]
        self.offset += 1
        return batch

    def get_buffer(self):
        return self.mbs


def _run_streams(monkeypatch, step, streams, counts, tracker, **kwargs):
    helper = SimpleNamespace(tracker=tracker, clean_loss_in_tracker=tracker.clear)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kw: None)
    return run_mtp_train(monkeypatch, step, streams, counts, helper, **kwargs)


def test_streaming_mtp_windows_keep_pg_gradients_and_average_auxiliary_gradients(monkeypatch):
    events = []
    streams = [_Stream([1, None, 3], events), _Stream([2, None, 4, None, 6], events, window=1)]
    originals = [[batch.copy() for batch, _ in stream.mbs] for stream in streams]
    gradients = []

    def native_step(args, rollout_id, step_id, iterators, model, optimizer, scheduler, count, global_samples):
        stream = streams[step_id]
        assert stream.offset == 0, "Preparation must stay inside train_one_step, after optimizer offload"
        iterators, count = model_module._prepare_mtp_training_window(args, iterators, count, model)
        assert stream.offset == len(stream.mbs), "The current window must be collected before scheduling"
        assert all(future.offset == 0 for future in streams[step_id + 1 :]), "The next window was collected too early"
        assert count == len(stream.mbs)
        assert global_samples == stream.window_quota
        assert isinstance(iterators[0], MicroBatchListIterator)
        events.append(("train", step_id))
        pg_weight = torch.tensor(1.0, requires_grad=True)
        mtp_weight = torch.tensor(1.0, requires_grad=True)
        auxiliary_sum = 0.0
        for index, (batch, meta) in enumerate(iterators[0]):
            assert meta is stream.mbs[index][1]
            assert batch["__loss_scale__"] == pytest.approx(stream.loss_scale * count)
            forward_kwargs = {"loss_mask": batch["full_loss_masks"]}
            model_module._attach_mtp_forward_kwargs(args, batch, forward_kwargs)
            pg_loss = pg_weight * batch["pg"] * batch["__loss_scale__"]
            if batch["__is_dummy__"]:
                pg_loss = 0.0 * pg_loss
            auxiliary = batch["mtp"] * forward_kwargs["loss_mask"].sum()
            auxiliary_sum += float(auxiliary)
            mtp_loss = args.mtp_loss_scaling_factor * mtp_weight * auxiliary
            # Auxiliary injection has its own backward scale, independent of PG's scalar.
            torch.autograd.backward((pg_loss, mtp_loss), (torch.tensor(1.0 / count), torch.tensor(1.0 / count)))
        gradients.append((pg_weight.grad.item(), mtp_weight.grad.item()))
        tracker["values"] = torch.tensor([args.mtp_loss_scaling_factor * auxiliary_sum])
        tracker["relax_mtp_microbatch_raw_ce"] = torch.tensor([auxiliary_sum])
        return {}, 0.0

    tracker = {}
    counts = [1, 1]
    logs = _run_streams(monkeypatch, native_step, streams, counts, tracker)
    # Independent oracles: PG keeps sample weights; MTP averages over all scheduled mbs.
    assert [pg for pg, _ in gradients] == pytest.approx([2.0, 6.0])
    assert [mtp for _, mtp in gradients] == pytest.approx([0.4 / 3, 1.2 / 5])
    assert [entry["train/mtp_loss"] for entry in logs] == pytest.approx([4.0 / 3, 12.0 / 5])
    assert [entry["train/mtp_objective"] for entry in logs] == pytest.approx([0.4 / 3, 1.2 / 5])
    assert events.index(("train", 0)) < events.index(("fetch", 1, 0))
    assert all(isinstance(stream, _Stream) for stream in streams)
    assert counts == [1, 1]
    for stream, snapshots in zip(streams, originals, strict=True):
        assert stream.get_buffer() is stream.mbs
        for (batch, _), snapshot in zip(stream.mbs, snapshots, strict=True):
            assert batch.keys() == snapshot.keys()
            assert all(batch[key] is value for key, value in snapshot.items())
            torch.testing.assert_close(batch["full_loss_masks"], torch.ones(1, 1))


@pytest.mark.parametrize("enable_mtp,per_token", [(False, False), (True, True)])
def test_streaming_without_microbatch_mtp_normalization_stays_lazy(monkeypatch, enable_mtp, per_token):
    stream = _Stream([1, 2, 3], [])

    def streaming_step(args, rollout_id, step_id, iterators, model, optimizer, scheduler, count, global_samples):
        iterators, count = model_module._prepare_mtp_training_window(args, iterators, count, model)
        assert iterators == [stream]
        assert stream.offset == 0
        assert count == 1
        batches = list(iterators[0])
        assert len(batches) == 3
        if enable_mtp:
            # The legacy tracker sums unweighted CE means across microbatches.
            tracker["_relax_mtp_unscaled_ce"] = True
            tracker["values"] = torch.tensor([sum(batch["mtp"] for batch, _ in batches)])
        return {}, 0.0

    tracker = {}
    logs = _run_streams(
        monkeypatch, streaming_step, [stream], [1], tracker, enable_mtp=enable_mtp, per_token=per_token
    )
    if enable_mtp:
        assert logs[0]["train/mtp_raw_ce"] == pytest.approx(2.0)
        assert logs[0]["train/mtp_objective"] == pytest.approx(0.2)
        assert logs[0]["train/mtp_loss"] == pytest.approx(0.2)


def test_streaming_mtp_rejects_an_empty_window_before_scheduling():
    args = Namespace(enable_mtp_training=True, calculate_per_token_loss=False)
    with pytest.raises(RuntimeError, match="(?i)(empty|zero|microbatch)"):
        model_module._prepare_mtp_training_window(
            args, [_Stream([], [])], 1, [SimpleNamespace(config=SimpleNamespace())]
        )


def test_fixed_mtp_iterator_is_not_collected_or_scaled_twice():
    args = Namespace(enable_mtp_training=True, calculate_per_token_loss=False)
    model = SimpleNamespace(config=SimpleNamespace(fine_grained_activation_offloading=True))
    source = _Stream([1, None, 3], [])
    fixed = MicroBatchListIterator(source.mbs, loss_scale=source.loss_scale)
    iterators = [fixed]
    prepared, count = model_module._prepare_mtp_training_window(args, iterators, 3, [model])
    assert prepared is iterators
    assert count == 3 and fixed.offset == 0
    assert [batch["__loss_scale__"] for batch, _ in fixed] == [0.25, 0.25, 0.25]


def test_streaming_mtp_rejects_activation_offload_before_consuming_data():
    # The actual model config is authoritative even when the CLI flag differs.
    args = Namespace(
        enable_mtp_training=True, calculate_per_token_loss=False, fine_grained_activation_offloading=False
    )
    model = SimpleNamespace(config=SimpleNamespace(fine_grained_activation_offloading=True))
    for count in (2, 4):
        stream = _Stream(range(1, count + 1), [])
        with pytest.raises(
            ValueError, match="Disable --fine-grained-activation-offloading or --use-dynamic-batch-size"
        ):
            model_module._prepare_mtp_training_window(args, [stream], 1, [model])
        assert stream.offset == 0
        assert stream.events == []


def test_streaming_mtp_collects_after_optimizer_offload_zero_grad_and_hook(monkeypatch):
    events = []
    args = Namespace(
        enable_mtp_training=True,
        calculate_per_token_loss=False,
        advantage_estimator="grpo",
        custom_megatron_before_train_step_hook_path="test.before_step",
        use_rollout_indexer_replay=False,
        use_dynamic_batch_size=False,
        recompute_loss_function=False,
    )
    monkeypatch.setattr(misc, "load_function", lambda _: lambda *args: events.append("hook"))
    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(
        model_module, "capture_hooks", SimpleNamespace(begin_step_for=lambda *args: events.append("capture"))
    )
    monkeypatch.setattr(model_module, "collect_manual_gc", lambda _: events.append("gc"))

    def before_schedule():
        raise RuntimeError("window prepared before model computation")

    monkeypatch.setattr(model_module, "PackingMetrics", before_schedule)
    optimizer = SimpleNamespace(
        config=SimpleNamespace(chunked_optimizer_state_offload=True),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        offload_optimizer_state_for_forward=lambda **kwargs: events.append("offload"),
        zero_grad=lambda: events.append("optimizer_zero"),
    )
    model = SimpleNamespace(config=SimpleNamespace(), zero_grad_buffer=lambda: events.append("model_zero"))
    for step_id in range(2):
        events.clear()
        stream = _Stream([1, None, 3], events, window=step_id)
        with pytest.raises(RuntimeError, match="window prepared before model computation"):
            model_module.train_one_step(args, 0, step_id, [stream], [model], optimizer, None, 1, 2)
        assert events[:6] == ["capture", "offload", "model_zero", "optimizer_zero", "gc", "hook"]
        assert events[6] == ("fetch", step_id, 0)
        assert stream.mb_count == 3
