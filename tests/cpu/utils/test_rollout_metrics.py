# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rollout statistics must be usable without starting or importing a
runtime."""

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from relax.utils.metrics.rollout_metrics import (
    compute_metrics_from_samples,
    compute_mopd_metrics,
    compute_perf_metrics_from_samples,
)
from relax.utils.types import Sample


def _args(**overrides):
    values = dict(
        advantage_estimator="grpo",
        opd_teacher_key=None,
        reward_key=None,
        log_reward_category=None,
        log_passrate=False,
        n_samples_per_prompt=2,
        partial_rollout=False,
        fully_async=False,
        rollout_num_gpus=2,
        sglang_speculative_algorithm=None,
        custom_reward_post_process_path=None,
        agentic_custom_advantage_path=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_rollout_metrics_and_scale_types_import_without_deployment_dependencies():
    # A fresh process prevents earlier tests' imports/stubs from hiding a
    # dependency. Exercise MOPD too, so a lazy runtime import cannot evade this.
    script = """
import importlib.abc
import sys
from types import SimpleNamespace

class NoRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'ray', 'sglang', 'sglang_router', 'transfer_queue', 'megatron'}:
            raise AssertionError(f'Unexpected runtime dependency: {fullname}')

sys.meta_path.insert(0, NoRuntimeImports())
from relax.distributed.ray.rollout_scale_types import ScaleOutRequest, ScaleOutStatus
from relax.utils.metrics.rollout_metrics import compute_metrics_from_samples
from relax.utils.types import Sample

args = SimpleNamespace(advantage_estimator='grpo', reward_key=None,
                       log_reward_category=None, log_passrate=False, opd_teacher_key='source', sglang_speculative_algorithm=None)
sample = Sample(response='ok', response_length=1, reward=1.0,
                metadata={'source': 'fixture'}, teacher_log_probs=[-2.0], rollout_log_probs=[-1.0])
assert compute_metrics_from_samples(args, [sample])['by_source/fixture/logp_gap'] == 1.0
assert ScaleOutRequest('request', ScaleOutStatus.ACTIVE).is_terminal()
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_rollout_metrics_preserve_reward_categories_cache_and_effective_lengths():
    args = _args(reward_key="score", log_reward_category="category", sglang_speculative_algorithm="EAGLE")
    samples = [
        Sample(
            index=1,
            group_index=1,
            response="first",
            response_length=4,
            loss_mask=[1, 0, 1, 0],
            reward={"score": 1.0, "category": "ok", "quality": 0.5},
            status=Sample.Status.COMPLETED,
            multimodal_train_inputs={"image_grid_thw": [[1, 4, 4]]},
            prefix_cache_info=Sample.PrefixCacheInfo(cached_tokens=4, total_prompt_tokens=8),
        ),
        Sample(
            index=2,
            group_index=1,
            response="second",
            response_length=4,
            reward={"score": 0.0, "quality": 1.0},
            status=Sample.Status.TRUNCATED,
            prefix_cache_info=Sample.PrefixCacheInfo(cached_tokens=2, total_prompt_tokens=4),
        ),
        Sample(index=3, response="unscored", response_length=3, reward=None),
    ]
    samples[0].spec_info.add({"spec_accept_token_num": 2, "spec_draft_token_num": 4})
    samples[1].spec_info.add({"spec_accept_token_num": 3, "spec_draft_token_num": 5})
    before = copy.deepcopy(samples)

    metrics = compute_metrics_from_samples(args, samples)

    assert metrics["response_len/mean"] == 3.0
    assert metrics["response_len/min"] == 2
    assert metrics["response_len/max"] == 4
    assert metrics["raw_reward"] == 0.5
    assert metrics["quality/mean"] == 0.75
    assert metrics["error_cat/ok"] == 1.0
    assert metrics["truncated_ratio"] == pytest.approx(1 / 3)
    assert metrics["repetition_frac"] == 0.0
    assert metrics["prefix_cache_hit_rate"] == 0.5
    assert metrics["avg_cached_tokens_per_sample"] == 2.0
    assert metrics["spec_accept_rate"] == pytest.approx(5 / 9)
    assert metrics["image_count/mean"] == pytest.approx(1 / 3)
    assert metrics["multimodal_token_count/max"] == 4
    assert samples == before
    assert "prefix_cache_attribution_coverage" not in metrics

    args.sglang_enable_hierarchical_cache = True
    enabled = compute_metrics_from_samples(args, samples)
    assert enabled["prefix_cache_unattributed_cached_tokens"] == 6
    assert enabled["prefix_cache_attribution_coverage"] == 0.0


def _cache_sample(**meta):
    sample = Sample(response="ok", response_length=1)
    sample.update_from_meta_info(_args(), {"finish_reason": {"type": "stop"}, **meta})
    return Sample.from_dict(json.loads(json.dumps(sample.to_dict())))


@pytest.mark.parametrize(
    ("details", "device", "host", "unattributed", "coverage"),
    [
        ({"device": 80, "host": 0, "storage": None}, 80, 0, 0, 1.0),
        ({"device": 80, "is_remote": True}, 80, 0, 0, 1.0),
        ({"host": 80, "p2p": 0}, 0, 80, 0, 1.0),
        (None, 0, 0, 80, 0.0),
    ],
)
def test_prefix_cache_sources_survive_json(details, device, host, unattributed, coverage):
    sample = _cache_sample(prompt_tokens=100, cached_tokens=80, cached_tokens_details=details)
    metrics = compute_metrics_from_samples(_args(sglang_enable_hierarchical_cache=True), [sample])
    assert metrics["prefix_cache_hit_rate"] == 0.8
    assert metrics["prefix_cache_device_cached_tokens"] == device
    assert metrics["prefix_cache_host_cached_tokens"] == host
    assert metrics["prefix_cache_unattributed_cached_tokens"] == unattributed
    assert metrics["prefix_cache_attribution_coverage"] == coverage
    assert not any(k.startswith("prefix_cache_storage_") for k in metrics)


def test_prefix_cache_tier_rates_include_cold_prompts():
    cold = _cache_sample(prompt_tokens=10, cached_tokens=0, cached_tokens_details=None)
    metrics = compute_metrics_from_samples(
        _args(sglang_enable_hierarchical_cache=True, sglang_hicache_storage_backend="mooncake"), [cold]
    )
    assert metrics["prefix_cache_storage_cached_tokens"] == metrics["prefix_cache_storage_hit_rate"] == 0
    assert "prefix_cache_attribution_coverage" not in metrics

    hit = _cache_sample(
        prompt_tokens=10, cached_tokens=8, cached_tokens_details={"device": 1, "host": 1, "storage": 6}
    )
    metrics = compute_metrics_from_samples(_args(), [hit, cold])
    assert metrics["avg_cached_tokens_per_sample"] == 4
    assert metrics["prefix_cache_hit_rate"] == 0.4
    assert metrics["prefix_cache_device_hit_rate"] == metrics["prefix_cache_host_hit_rate"] == 0.05
    assert metrics["prefix_cache_storage_hit_rate"] == 0.3
    assert metrics["prefix_cache_storage_cached_tokens"] == 6
    assert metrics["prefix_cache_unattributed_cached_tokens"] == 0
    assert metrics["prefix_cache_attribution_coverage"] == 1.0


def test_prefix_cache_resampling_resets_all_tiers():
    from relax.engine.rollout.data_source import _shallow_copy_sample

    sample = _cache_sample(
        prompt_tokens=100,
        cached_tokens=80,
        cached_tokens_details={"device": 50, "host": 20, "storage": 10, "storage_backend": "mooncake"},
    )
    assert _shallow_copy_sample(sample).prefix_cache_info == Sample.PrefixCacheInfo()
    assert sample.prefix_cache_info == Sample.PrefixCacheInfo(80, 100, 50, 20, 10)
    metrics = compute_metrics_from_samples(_args(), [sample])
    rates = [metrics[f"prefix_cache_{tier}_hit_rate"] for tier in ("device", "host", "storage")]
    assert sum(rates) == pytest.approx(metrics["prefix_cache_hit_rate"])
    assert not any("mooncake" in key for key in metrics)


def test_prefix_cache_legacy_and_missing_details_keep_totals():
    legacy = Sample.from_dict(
        {"status": "completed", "prefix_cache_info": {"cached_tokens": 4, "total_prompt_tokens": 8}}
    )
    assert legacy.prefix_cache_info == Sample.PrefixCacheInfo(cached_tokens=4, total_prompt_tokens=8)
    for data, prompt in [({"cached_tokens": None, "total_prompt_tokens": 8}, 8), (None, 0), ([8], 0)]:
        restored = Sample.from_dict({"status": "completed", "prefix_cache_info": data})
        assert restored.prefix_cache_info == Sample.PrefixCacheInfo(total_prompt_tokens=prompt)
        assert compute_metrics_from_samples(_args(), [restored])["prefix_cache_hit_rate"] == 0
    stale = Sample.PrefixCacheInfo.from_dict(
        {"cached_tokens": None, "total_prompt_tokens": 8, "device_cached_tokens": 8}
    )
    assert stale == Sample.PrefixCacheInfo(total_prompt_tokens=8)
    partial = Sample.PrefixCacheInfo(4, 8, 1, 1, 0)
    assert Sample.PrefixCacheInfo.from_dict(partial.to_dict()) == partial
    missing = _cache_sample(prompt_tokens=8, cached_tokens=4)
    hit = _cache_sample(prompt_tokens=8, cached_tokens=4, cached_tokens_details={"device": 3, "host": 1})
    for sample in (legacy, missing):
        metrics = compute_metrics_from_samples(_args(), [sample])
        assert {k for k in metrics if k.startswith("prefix_cache_")} == {"prefix_cache_hit_rate"}
        metrics = compute_metrics_from_samples(_args(), [sample, hit])
        assert metrics["prefix_cache_attribution_coverage"] == 0.5
        assert metrics["prefix_cache_unattributed_cached_tokens"] == 4
        assert metrics["prefix_cache_hit_rate"] == 0.5


def _capture_prefix_cache_warnings(monkeypatch, caplog):
    from relax.utils import types

    # Lazy logging setup can replace the root handlers on the first warning.
    monkeypatch.setattr(types.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(types.logger, "propagate", False)
    monkeypatch.setattr(types, "_PREFIX_CACHE_WARNED_REASONS", set())


def test_prefix_cache_inconsistent_details_warn_once(monkeypatch, caplog):
    from relax.utils import types

    _capture_prefix_cache_warnings(monkeypatch, caplog)
    for _ in range(2):
        for prompt, details in [(100, None), (50, {"device": 80}), (100, [80]), (100, {"device": 80, "p2p": 1})]:
            sample = _cache_sample(prompt_tokens=prompt, cached_tokens=80, cached_tokens_details=details)
            assert sample.prefix_cache_info == Sample.PrefixCacheInfo(80, prompt)
    warnings = [r.getMessage() for r in caplog.records if r.name == types.__name__ and r.levelname == "WARNING"]
    assert len(set(warnings)) == len(warnings) == 4

    caplog.clear()
    monkeypatch.setattr(types, "_PREFIX_CACHE_WARNED_REASONS", set())
    info = Sample.PrefixCacheInfo()
    for device in (60, 90):
        info.add({"prompt_tokens": 100, "cached_tokens": 80, "cached_tokens_details": {"device": device}})
    assert info == Sample.PrefixCacheInfo(160, 200)
    info.add({"prompt_tokens": 100, "cached_tokens": 80, "cached_tokens_details": {"host": 80}})
    assert info == Sample.PrefixCacheInfo(240, 300, 0, 80, 0)
    assert len([r for r in caplog.records if r.name == types.__name__ and r.levelname == "WARNING"]) == 1


@pytest.mark.parametrize(
    "details",
    [{"device": -1, "host": 81}, {"host": "80"}, {"device": True, "host": 79}, {"device": 80, "p2p": 1}, [80]],
)
def test_prefix_cache_invalid_details_reject_entire_hit(details):
    sample = _cache_sample(prompt_tokens=100, cached_tokens=80, cached_tokens_details=details)
    assert sample.prefix_cache_info == Sample.PrefixCacheInfo(80, 100)


@pytest.mark.parametrize(
    "meta, prompt",
    [
        ({}, 0),
        ({"prompt_tokens": None}, 0),
        ({"prompt_tokens": 0}, 0),
        ({"prompt_tokens": 79}, 79),
        ({"prompt_tokens": -1}, 0),
    ],
)
def test_prefix_cache_requires_enough_prompt_tokens(meta, prompt):
    sample = _cache_sample(**meta, cached_tokens=80, cached_tokens_details={"device": 80})
    assert sample.prefix_cache_info == Sample.PrefixCacheInfo(80, prompt)


def test_prefix_cache_null_totals():
    assert _cache_sample(prompt_tokens=None, cached_tokens=None).prefix_cache_info == Sample.PrefixCacheInfo()
    assert _cache_sample(prompt_tokens=10, cached_tokens=None).prefix_cache_info == Sample.PrefixCacheInfo(0, 10)


def test_rollout_metrics_unrewarded_samples_keep_non_reward_statistics():
    metrics = compute_metrics_from_samples(_args(log_reward_category="category"), [Sample(response_length=2)])
    assert metrics["response_len/mean"] == 2
    assert metrics["prefix_cache_hit_rate"] == 0.0
    assert "raw_reward" not in metrics
    assert not any(key.startswith(("zero_std/", "error_cat/", "by_source/")) for key in metrics)


def test_rollout_metrics_rloo_eval_omits_training_diagnostics():
    samples = [
        Sample(group_index=1, reward=0.0, response_length=2),
        Sample(group_index=1, reward=2.0, response_length=2),
    ]
    args = _args(advantage_estimator="rloo")

    training = compute_metrics_from_samples(args, samples)
    evaluation = compute_metrics_from_samples(args, samples, include_rloo_diagnostics=False)

    assert training["rloo/baseline_mean"] == 1.0
    assert training["rloo/adv_abs_mean"] == 2.0
    assert evaluation == {key: value for key, value in training.items() if not key.startswith("rloo/")}


def test_rollout_metrics_partial_staleness_counts_unique_samples():
    samples = [
        Sample(index=7, response_length=2, reward=1.0, metadata={"start_rollout_id": 2}),
        Sample(index=7, response_length=2, reward=1.0, metadata={"start_rollout_id": 4}),
        Sample(index=8, response_length=2, reward=1.0),
    ]
    metrics = compute_metrics_from_samples(_args(partial_rollout=True), samples, rollout_id=5)
    assert metrics["staleness/avg"] == pytest.approx(4 / 3)
    assert metrics["staleness/max"] == 3
    assert metrics["staleness/min"] == 0
    assert metrics["global_batch_size"] == 2
    assert metrics["zero_std/count_1.0"] == 1

    asynchronous = compute_metrics_from_samples(_args(partial_rollout=True, fully_async=True), samples, rollout_id=5)
    assert not any(key.startswith("staleness/") for key in asynchronous)
    assert "global_batch_size" not in asynchronous


def test_rollout_metrics_performance_uses_raw_and_effective_tokens():
    samples = [
        Sample(response_length=4, loss_mask=[1, 0, 1, 0], non_generation_time=1.0),
        Sample(response_length=2, non_generation_time=2.0),
    ]
    metrics = compute_perf_metrics_from_samples(_args(), samples, rollout_time=4.0)

    assert metrics["tokens_per_gpu_per_sec"] == 0.75
    assert metrics["effective_tokens_per_gpu_per_sec"] == 0.5
    assert metrics["longest_sample_tokens_per_sec"] == 1.0
    assert metrics["longest_sample_non_generation_time"] == 1.0
    assert metrics["longest_sample_tokens_per_sec_without_non_generation"] == pytest.approx(4 / 3)
    assert metrics["longest_effective_sample_non_generation_time"] == 1.5
    assert metrics["longest_effective_sample_tokens_per_sec_without_non_generation"] == 0.8

    no_wait = compute_perf_metrics_from_samples(_args(rollout_num_gpus=0), [Sample(response_length=4)], 2.0)
    assert no_wait == {
        "rollout_time": 2.0,
        "longest_sample_tokens_per_sec": 2.0,
        "longest_effective_sample_tokens_per_sec": 2.0,
    }


def test_rollout_metrics_mopd_preserves_per_sample_logprob_pairing():
    samples = [
        Sample(
            reward=1.0, metadata={"source": "math/qa-v1"}, teacher_log_probs=[-2.0, -4.0], rollout_log_probs=[-1.0]
        ),
        Sample(reward=0.0, metadata={"source": "math/qa-v1"}, teacher_log_probs=[-10.0]),
        Sample(reward=0.5, metadata={"source": "math/qa-v1"}, rollout_log_probs=[-20.0]),
        Sample(reward=0.0),
    ]
    metrics = compute_mopd_metrics(_args(opd_teacher_key="source"), samples)
    assert metrics == {
        "by_source/math_qa_v1/accuracy": pytest.approx(1 / 3),
        "by_source/math_qa_v1/mean_reward": 0.5,
        "by_source/math_qa_v1/teacher_logp": -6.5,
        "by_source/math_qa_v1/student_logp": -10.5,
        "by_source/math_qa_v1/logp_gap": 2.0,
        "by_source/math_qa_v1/rkl_approx": 1.0,
        "by_source/unknown/accuracy": 0.0,
        "by_source/unknown/mean_reward": 0.0,
    }
    assert compute_mopd_metrics(_args(), samples) == {}
    assert compute_mopd_metrics(_args(opd_teacher_key="source"), []) == {}


def test_rollout_metrics_mopd_legacy_import_is_the_same_function():
    from relax.utils.opd.opd_utils import compute_mopd_metrics as legacy

    assert legacy is compute_mopd_metrics
