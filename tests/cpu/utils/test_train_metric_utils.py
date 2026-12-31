# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch.distributed as dist
import torch.multiprocessing as mp

from relax.utils.training import train_metric_utils


class FakeTimer:
    def __init__(self):
        self.seq_lens = [100, 200]
        self.response_lens = [50, 100]

    def log_dict(self):
        return {
            "actor_train": 2.0,
            "log_probs": 1.0,
            "ref_log_probs": 1.0,
            "train_wait": 1.0,
            "train": 2.0,
        }

    def reset(self):
        pass


def _collect_perf_metrics(monkeypatch, peak_tflops, **extra_args):
    timer = FakeTimer()
    flops_counter = Mock()
    flops_counter.estimate.return_value = (300.0, peak_tflops)
    # Bare Mocks auto-generate child mocks for unknown attributes; this
    # counter models a backend without resolved backend-side states.
    flops_counter.vision_freeze_state = None
    flops_counter.ple_freeze_state = None
    flops_counter.mtp_state = None
    logged_metrics = {}

    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(
        train_metric_utils.tracking_utils,
        "log",
        lambda _args, metrics, step_key: logged_metrics.update(metrics),
    )

    args = Namespace(
        wandb_always_use_train_step=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        freeze_language_model=False,
        lora_rank=0,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
        **extra_args,
    )
    train_metric_utils.log_perf_data_raw(
        rollout_id=3,
        args=args,
        is_primary_rank=True,
        flops_counter=flops_counter,
        world_size=2,
    )

    return logged_metrics


def test_log_perf_data_raw_omits_non_finite_peak_metrics(monkeypatch):
    logged_metrics = _collect_perf_metrics(monkeypatch, float("inf"))

    assert "perf/actor_train_tflops" in logged_metrics
    assert "perf/device_peak_tflops" not in logged_metrics
    assert "perf/mfu/actor_train" not in logged_metrics
    assert all(math.isfinite(value) for value in logged_metrics.values() if isinstance(value, float))


def test_log_perf_data_raw_sends_extra_metrics_in_the_same_call(monkeypatch):
    calls = []
    monkeypatch.setattr(train_metric_utils, "Timer", FakeTimer)
    monkeypatch.setattr(
        train_metric_utils.tracking_utils, "log", lambda _args, metrics, step_key: calls.append(dict(metrics))
    )

    train_metric_utils.log_perf_data_raw(
        rollout_id=3,
        args=Namespace(
            wandb_always_use_train_step=False,
            freeze_vision_model=False,
            freeze_vision_projection=False,
            freeze_language_model=False,
            lora_rank=0,
            freeze_params_name_list=None,
            only_train_params_name_list=None,
        ),
        is_primary_rank=True,
        extra_metrics={"straggler/self/median_ms": 700.0},
    )

    assert len(calls) == 1
    assert calls[0]["straggler/self/median_ms"] == 700.0
    assert calls[0]["perf/step_time"] == 3.0


def test_log_perf_data_raw_reports_mfu_for_known_peak(monkeypatch):
    logged_metrics = _collect_perf_metrics(monkeypatch, 100.0)

    assert logged_metrics["perf/device_peak_tflops"] == 100.0
    assert logged_metrics["perf/mfu/actor_train"] == 0.75


def test_log_perf_data_raw_reports_baseline_per_card_throughput(monkeypatch):
    logged_metrics = _collect_perf_metrics(monkeypatch, 100.0)

    assert logged_metrics["perf/actor_train_tok_per_s"] == 150.0
    assert logged_metrics["perf/actor_train_tok_per_s_per_card"] == 75.0
    assert logged_metrics["perf/step_token_per_s_per_card"] == 50.0
    assert logged_metrics["perf/step_resp_token_per_s_per_card"] == 25.0


def _check_npu_card_counts(rank: int, rendezvous: str) -> None:
    from relax.utils import device

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        # The two logical chips of card 3 need not be consecutive in a container.
        mapping = "3 0 0 6 Ascend910\n3 1 2 7 Ascend910\n3 2 - - Mcu\n4 0 1 8 Ascend910"
        props = SimpleNamespace(name="Ascend910_9392")
        group = dist.group.WORLD
        with (
            patch.object(device.device_module, "get_device_properties", return_value=props),
            patch("subprocess.check_output", return_value=mapping),
        ):
            count = train_metric_utils.count_training_npu_cards
            assert count(group, "a", str(2 * rank)) == 1
            assert count(group, "a", str(rank)) == 2
            assert count(group, f"node-{rank}", "0") == 2
            assert count(group, "a", str(3 * rank)) is None
    finally:
        dist.destroy_process_group()


def test_training_card_count_distinguishes_local_chips_and_node_boundaries(tmp_path: Path) -> None:
    mp.spawn(_check_npu_card_counts, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_dual_die_910c_uses_physical_cards_for_throughput_and_logical_peaks_for_mfu(monkeypatch):
    metrics = _collect_perf_metrics(monkeypatch, 354.0, train_physical_cards=1)
    # Two logical ranks on one card. Training takes 2 s, the whole step takes 3 s.
    assert metrics["perf/actor_train_tok_per_s_per_card"] == 150
    assert metrics["perf/step_token_per_s_per_card"] == 100
    assert metrics["perf/step_resp_token_per_s_per_card"] == 50
    assert metrics["perf/actor_train_tflops"] == 75
    assert metrics["perf/mfu/actor_train"] == 75 / 354


def test_unknown_npu_placement_omits_only_per_card_rates(monkeypatch):
    metrics = _collect_perf_metrics(monkeypatch, 354.0, train_physical_cards=None)
    assert "perf/actor_train_tok_per_s_per_card" not in metrics
    assert metrics["perf/actor_train_tok_per_s"] == 150
    assert metrics["perf/mfu/actor_train"] == 75 / 354


def test_projection_counts_are_training_only_and_consumed_once(monkeypatch):
    timer = FakeTimer()
    timer.head_projection_tokens = {"lm_head_tokens": 43, "mtp_head_tokens": 41}
    counter = Mock()
    counter.estimate.return_value = (300.0, 100.0)
    # The resolved vision freeze state is persistent and forwarded on every
    # estimate call, unlike the once-only head projection counts.
    counter.vision_freeze_state = (True, True)
    counter.ple_freeze_state = None
    counter.mtp_state = None
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda *a, **k: None)
    args = Namespace(
        wandb_always_use_train_step=False,
        freeze_language_model=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        lora_rank=0,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
    )
    for rollout in range(2):
        train_metric_utils.log_perf_data_raw(rollout, args, True, counter, world_size=2)
    calls = counter.estimate.call_args_list
    assert calls[0].kwargs["lm_head_tokens"] == 43
    assert calls[0].kwargs["mtp_head_tokens"] == 41
    for call in calls[1:]:
        assert "lm_head_tokens" not in call.kwargs
        assert "mtp_head_tokens" not in call.kwargs
    assert all(call.kwargs["resolved_vision_freeze"] == (True, True) for call in calls)


def test_log_perf_data_raw_forwards_backend_side_states_to_estimate(monkeypatch):
    # Turbo configures its MTP depth from the YAML alone (no args-side MTP
    # flags exist) and force-freezes the PLE lookup table without VP; the
    # backend reports both states on the counter, and every estimate call
    # must receive them instead of the estimator falling back to the
    # args-side defaults.
    timer = FakeTimer()
    counter = Mock()
    counter.estimate.return_value = (300.0, 100.0)
    counter.vision_freeze_state = None
    counter.ple_freeze_state = (True, False)
    counter.mtp_state = {
        "enable_mtp_training": True,
        "mtp_num_layers": 1,
        "mtp_detach_paths": (),
    }
    monkeypatch.setattr(train_metric_utils, "Timer", lambda: timer)
    monkeypatch.setattr(train_metric_utils.tracking_utils, "log", lambda *a, **k: None)
    args = Namespace(
        wandb_always_use_train_step=False,
        freeze_language_model=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        lora_rank=0,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
    )
    train_metric_utils.log_perf_data_raw(3, args, True, counter, world_size=2)

    assert counter.estimate.call_count >= 1
    for call in counter.estimate.call_args_list:
        assert call.kwargs["enable_mtp_training"] is True
        assert call.kwargs["mtp_num_layers"] == 1
        assert call.kwargs["mtp_detach_paths"] == ()
        assert call.kwargs["resolved_ple_freeze"] == (True, False)
