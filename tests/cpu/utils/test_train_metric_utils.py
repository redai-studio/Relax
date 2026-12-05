# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from argparse import Namespace
from functools import partial
from unittest.mock import Mock

import pytest

from relax.utils.training import flops_counter, train_metric_utils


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


def _collect_perf_metrics(monkeypatch, peak_tflops):
    timer = FakeTimer()
    flops_counter = Mock()
    flops_counter.estimate.return_value = (300.0, peak_tflops)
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


def collect_model_perf_metrics(monkeypatch, config, *, lora_rank=0, **policy):
    logged_metrics = {}
    # Use a public GPU model as a fixture without probing the test host.
    monkeypatch.setattr(
        flops_counter,
        "get_device_peak_flops",
        partial(flops_counter.get_device_peak_flops, device_name="NVIDIA H100 PCIe"),  # gitleaks:allow
    )
    monkeypatch.setattr(train_metric_utils, "Timer", FakeTimer)
    monkeypatch.setattr(
        train_metric_utils.tracking_utils, "log", lambda _, metrics, **kw: logged_metrics.update(metrics)
    )
    args = dict(
        wandb_always_use_train_step=False,
        freeze_vision_model=False,
        freeze_vision_projection=False,
        freeze_language_model=False,
        lora_rank=lora_rank,
        freeze_params_name_list=None,
        only_train_params_name_list=None,
    )
    args.update(policy)
    train_metric_utils.log_perf_data_raw(0, Namespace(**args), True, flops_counter.FlopsCounter(config), world_size=2)
    return logged_metrics


@pytest.fixture
def dense_config():
    return Namespace(
        model_type="qwen3",
        hidden_size=8,
        vocab_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        tie_word_embeddings=True,
    )


def test_log_perf_data_raw_omits_legacy_lora_flops(monkeypatch, dense_config):
    metrics = collect_model_perf_metrics(monkeypatch, dense_config, lora_rank=8)
    assert not any(key.endswith("_tflops") and key != "perf/device_peak_tflops" for key in metrics)
    assert not any(key.startswith("perf/mfu/") for key in metrics)
    assert metrics["perf/actor_train_time"] == 2.0
    assert metrics["perf/actor_train_tok_per_s_per_card"] == 75.0


def test_log_perf_data_raw_counts_one_tied_head_and_normalizes_by_pcie_peak(monkeypatch, dense_config):
    metrics = collect_model_perf_metrics(monkeypatch, dense_config)
    # Q/K/V/O = 192, SwiGLU = 384 and one output head = 512 matrix weights.
    # The legacy causal attention approximation contributes 2.4M train FLOPs
    # across the two documents. The tied input lookup adds no matrix multiplies.
    train_flops = 4_358_400
    forward_flops = 1_452_800
    train_tflops = train_flops / (2 * 2 * 1e12)
    forward_tflops = forward_flops / (1 * 2 * 1e12)
    assert metrics["perf/actor_train_tflops"] == pytest.approx(train_tflops, rel=1e-9, abs=0)
    assert metrics["perf/log_probs_tflops"] == pytest.approx(forward_tflops, rel=1e-9, abs=0)
    assert metrics["perf/ref_log_probs_tflops"] == pytest.approx(forward_tflops, rel=1e-9, abs=0)
    assert metrics["perf/device_peak_tflops"] == 756.0
    assert metrics["perf/mfu/actor_train"] == pytest.approx(train_tflops / 756, rel=1e-9, abs=0)
    assert metrics["perf/mfu/actor_infer"] == pytest.approx(forward_tflops / 756, rel=1e-9, abs=0)
    assert metrics["perf/mfu/ref_infer"] == pytest.approx(forward_tflops / 756, rel=1e-9, abs=0)
